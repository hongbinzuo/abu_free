"""
Signal Audit — replay candle data against pending trading plans
and classify outcomes (stop loss, target hit, time stop, etc.).
"""

import sys
import time
from collections import Counter
from datetime import datetime
from statistics import mean

import ccxt
import pandas as pd

from config import DUCKDB_PATH
from db_manager import DBManager

# --- Shared instances (same pattern as market_scanner.py) ---

TIMEFRAME = "1h"
EXCHANGE_MAX_RETRIES = 3
EXCHANGE_BACKOFF_SECONDS = 1.5

db = DBManager(DUCKDB_PATH)
exchange = ccxt.gateio(
    {
        "enableRateLimit": True,
        "timeout": 30000,
        "options": {"defaultType": "swap"},
    }
)


def _ts():
    return f"[{datetime.now():%Y-%m-%d %H:%M:%S}]"


def _fmt_price(value):
    """Format price without scientific notation."""
    s = f"{value:.10f}"
    return s.rstrip("0").rstrip(".")


def _parse_price(value):
    """Safely parse a VARCHAR price to float."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def _call_exchange_with_retry(label, fn, *args, retries=EXCHANGE_MAX_RETRIES, **kwargs):
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            return fn(*args, **kwargs)
        except (ccxt.NetworkError, ccxt.ExchangeNotAvailable) as e:
            last_error = e
            wait_s = EXCHANGE_BACKOFF_SECONDS * (2 ** (attempt - 1))
            time.sleep(wait_s)
        except ccxt.ExchangeError as e:
            raise
    raise last_error


def _fetch_candles_since(symbol, timeframe, since_dt):
    """
    Fetch candles from since_dt to now.
    Uses DB cache first, only fetches missing tail from exchange.
    Saves new candles back to DB for next run.
    """
    # 1. Check DB cache
    cached = db.get_candles_since(symbol, timeframe, since_dt)
    latest_ts = db.get_latest_candle_ts(symbol, timeframe)

    # 2. Determine what we still need from exchange
    if latest_ts is not None:
        # Fetch from latest cached + 1ms to avoid overlap
        fetch_since_ms = int(latest_ts.timestamp() * 1000) + 1
    else:
        fetch_since_ms = int(since_dt.timestamp() * 1000)

    now_ms = int(datetime.now().timestamp() * 1000)

    # 3. Fetch missing candles from exchange
    new_ohlcv = []
    batch_size = 500
    while fetch_since_ms < now_ms:
        ohlcv = _call_exchange_with_retry(
            f"fetch_ohlcv {symbol}",
            exchange.fetch_ohlcv,
            symbol,
            timeframe,
            since=fetch_since_ms,
            limit=batch_size,
        )
        if not ohlcv:
            break
        new_ohlcv.extend(ohlcv)
        last_ts = ohlcv[-1][0]
        if last_ts <= fetch_since_ms:
            break
        fetch_since_ms = last_ts + 1
        time.sleep(0.1)

    # 4. Save new candles to DB
    if new_ohlcv:
        new_df = pd.DataFrame(
            new_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms")
        new_df.set_index("timestamp", inplace=True)
        new_df = new_df[~new_df.index.duplicated(keep="last")]
        db.save_candles(symbol, timeframe, new_df)

        # Merge with cached
        if not cached.empty:
            combined = pd.concat([cached, new_df])
            combined = combined[~combined.index.duplicated(keep="last")]
            return combined.sort_index()
        return new_df.sort_index()

    # No new data from exchange, return cached
    return cached


def _determine_same_bar_winner(bar, direction, stop_price, target_price):
    """
    Resolve same-bar stop+target conflict.
    Open-distance heuristic; conservative: stop wins ties.
    """
    open_price = bar["open"]
    dist_to_stop = abs(open_price - stop_price)
    dist_to_target = abs(open_price - target_price)
    if dist_to_stop < dist_to_target:
        return "stop"
    elif dist_to_target < dist_to_stop:
        return "target"
    return "stop"  # tie → conservative


def _simulate_trade(
    direction,
    entry_type,
    entry_price,
    stop_loss,
    target_1,
    target_2,
    invalidation_price,
    time_stop_bars,
    candles_df,
):
    """
    Bar-by-bar simulation of a trading plan.
    Returns dict: result, pnl_percent, duration_hours, exit_price.
    """
    entered = False
    entry_bar_idx = None
    actual_entry = entry_price

    # Phase 1: Entry detection
    for i, (ts, bar) in enumerate(candles_df.iterrows()):
        # Check invalidation before entry
        if invalidation_price is not None:
            if direction == "long" and bar["low"] <= invalidation_price:
                return {
                    "result": "NOT_ENTERED",
                    "pnl_percent": 0.0,
                    "duration_hours": 0.0,
                    "exit_price": None,
                }
            if direction == "short" and bar["high"] >= invalidation_price:
                return {
                    "result": "NOT_ENTERED",
                    "pnl_percent": 0.0,
                    "duration_hours": 0.0,
                    "exit_price": None,
                }

        # Check entry trigger
        triggered = False
        if entry_type == "market":
            actual_entry = bar["open"]
            triggered = True
        elif entry_type == "stop":
            if direction == "long" and bar["high"] >= entry_price:
                triggered = True
            elif direction == "short" and bar["low"] <= entry_price:
                triggered = True
        elif entry_type == "limit":
            if direction == "long" and bar["low"] <= entry_price:
                triggered = True
            elif direction == "short" and bar["high"] >= entry_price:
                triggered = True

        if triggered:
            entered = True
            entry_bar_idx = i
            entry_ts = ts
            break

    if not entered:
        return {
            "result": "NOT_ENTERED",
            "pnl_percent": 0.0,
            "duration_hours": 0.0,
            "exit_price": None,
        }

    # Phase 2: Exit detection (from entry bar onward)
    bars_in_trade = 0
    for i in range(entry_bar_idx, len(candles_df)):
        bar = candles_df.iloc[i]
        bar_ts = candles_df.index[i]
        bars_in_trade += 1

        # Check hits
        if direction == "long":
            stop_hit = bar["low"] <= stop_loss
            t1_hit = bar["high"] >= target_1
            t2_hit = bar["high"] >= target_2
            inv_hit = (
                invalidation_price is not None and bar["low"] <= invalidation_price
            )
        else:
            stop_hit = bar["high"] >= stop_loss
            t1_hit = bar["low"] <= target_1
            t2_hit = bar["low"] <= target_2
            inv_hit = (
                invalidation_price is not None and bar["high"] >= invalidation_price
            )

        # Resolve same-bar conflicts
        if stop_hit and (t1_hit or t2_hit):
            target_check = target_2 if t2_hit else target_1
            winner = _determine_same_bar_winner(bar, direction, stop_loss, target_check)
            if winner == "stop":
                return _make_result(
                    "STOP_LOSS", direction, actual_entry, stop_loss, entry_ts, bar_ts
                )
            else:
                if t2_hit:
                    return _make_result(
                        "TARGET_2", direction, actual_entry, target_2, entry_ts, bar_ts
                    )
                return _make_result(
                    "TARGET_1", direction, actual_entry, target_1, entry_ts, bar_ts
                )

        if stop_hit or inv_hit:
            return _make_result(
                "STOP_LOSS", direction, actual_entry, stop_loss, entry_ts, bar_ts
            )

        if t2_hit:
            return _make_result(
                "TARGET_2", direction, actual_entry, target_2, entry_ts, bar_ts
            )

        if t1_hit:
            return _make_result(
                "TARGET_1", direction, actual_entry, target_1, entry_ts, bar_ts
            )

        if bars_in_trade >= time_stop_bars:
            return _make_result(
                "TIME_STOP", direction, actual_entry, bar["close"], entry_ts, bar_ts
            )

    # Exhausted candles — still in trade
    last_bar = candles_df.iloc[-1]
    last_ts = candles_df.index[-1]
    return _make_result(
        "ACTIVE", direction, actual_entry, last_bar["close"], entry_ts, last_ts
    )


def _make_result(result, direction, entry_price, exit_price, entry_ts, exit_ts):
    if direction == "long":
        pnl = (exit_price - entry_price) / entry_price * 100
    else:
        pnl = (entry_price - exit_price) / entry_price * 100
    duration = (exit_ts - entry_ts).total_seconds() / 3600
    return {
        "result": result,
        "pnl_percent": round(pnl, 4),
        "duration_hours": round(duration, 2),
        "exit_price": exit_price,
    }


def _print_summary(results):
    total = len(results)
    if total == 0:
        print(f"\n{_ts()} No plans evaluated.")
        return

    by_result = Counter(r["result"] for r in results)
    resolved = [r for r in results if r["result"] not in ("NOT_ENTERED", "ACTIVE")]
    wins = [r for r in resolved if r["result"] in ("TARGET_1", "TARGET_2")]
    losses = [r for r in resolved if r["result"] == "STOP_LOSS"]
    time_stops = [r for r in resolved if r["result"] == "TIME_STOP"]

    win_rate = len(wins) / len(resolved) * 100 if resolved else 0
    avg_pnl = mean(r["pnl_percent"] for r in resolved) if resolved else 0
    avg_win = mean(r["pnl_percent"] for r in wins) if wins else 0
    avg_loss = mean(r["pnl_percent"] for r in losses) if losses else 0
    avg_dur = mean(r["duration_hours"] for r in resolved) if resolved else 0

    print(f"\n{'=' * 60}")
    print(f"{_ts()} SIGNAL AUDIT REPORT")
    print(f"{'=' * 60}")
    print(f"Total plans evaluated:  {total}")
    for label in [
        "NOT_ENTERED",
        "ACTIVE",
        "STOP_LOSS",
        "TARGET_1",
        "TARGET_2",
        "TIME_STOP",
    ]:
        print(f"  {label:<16} {by_result.get(label, 0)}")
    print(f"{'-' * 60}")
    print(f"Resolved trades:        {len(resolved)}")
    print(f"Win rate:               {win_rate:.1f}%  ({len(wins)}/{len(resolved)})")
    print(f"Avg PnL (resolved):     {avg_pnl:+.2f}%")
    print(f"Avg winner:             {avg_win:+.2f}%")
    print(f"Avg loser:              {avg_loss:+.2f}%")
    print(f"Avg duration:           {avg_dur:.1f}h")
    print(f"{'=' * 60}")

    # Per-trade detail
    print(f"\n{'=' * 60}")
    print("DETAIL")
    print(f"{'=' * 60}")
    for r in results:
        tag = r["result"]
        sym = r["symbol"]
        d = r["direction"]
        pnl = r["pnl_percent"]
        dur = r["duration_hours"]
        print(
            f"  #{r['plan_id']:<4} {sym:<22} {d:<6} {tag:<14} PnL:{pnl:+.2f}%  {dur:.1f}h"
        )


def run_audit():
    print(f"{_ts()} Loading pending trading plans...")
    plans_df = db.get_pending_plans()

    if plans_df.empty:
        print(f"{_ts()} No pending plans found.")
        return

    # Skip plans already evaluated with terminal results
    evaluated_ids = db.get_evaluated_plan_ids()
    if evaluated_ids:
        before = len(plans_df)
        plans_df = plans_df[~plans_df["id"].isin(evaluated_ids)]
        skipped = before - len(plans_df)
        if skipped:
            print(f"{_ts()} Skipping {skipped} already-evaluated plans.")

    if plans_df.empty:
        print(f"{_ts()} All plans already evaluated.")
        return

    print(f"{_ts()} {len(plans_df)} plans to evaluate.")

    print(f"{_ts()} Loading exchange markets...")
    exchange.load_markets()

    results = []
    for idx in range(len(plans_df)):
        row = plans_df.iloc[idx]
        plan_id = int(row["id"])
        symbol = row["symbol"]
        print(
            f"{_ts()} [{idx + 1}/{len(plans_df)}] Evaluating {symbol} (plan #{plan_id})..."
        )

        # Parse prices
        entry_price = _parse_price(row["entry_price"])
        stop_loss = _parse_price(row["stop_loss"])
        target_1 = _parse_price(row["target_price"])
        target_2 = _parse_price(row["target_2"])
        invalidation_price = row.get("invalidation_price")
        if isinstance(invalidation_price, float) and pd.isna(invalidation_price):
            invalidation_price = None
        time_stop_bars = row.get("time_stop_bars")
        if time_stop_bars is None or (
            isinstance(time_stop_bars, float) and pd.isna(time_stop_bars)
        ):
            time_stop_bars = 10
        else:
            time_stop_bars = int(time_stop_bars)
        direction = row["direction"]
        entry_type = row.get("entry_type") or "stop"
        if isinstance(entry_type, float) and pd.isna(entry_type):
            entry_type = "stop"
        created_at = pd.Timestamp(row["created_at"]).to_pydatetime()

        # Validate
        if any(v is None for v in [entry_price, stop_loss, target_1]):
            print(f"  Skipping: missing price data")
            continue
        if target_2 is None:
            target_2 = target_1
        if symbol not in exchange.markets:
            print(f"  Skipping: {symbol} not found on exchange")
            continue

        # Fetch candles
        try:
            candles = _fetch_candles_since(symbol, TIMEFRAME, created_at)
        except Exception as e:
            print(f"  Error fetching candles: {e}")
            continue

        if candles.empty or len(candles) < 2:
            print(f"  Not enough data yet, stays ACTIVE")
            results.append(
                {
                    "result": "ACTIVE",
                    "pnl_percent": 0.0,
                    "duration_hours": 0.0,
                    "symbol": symbol,
                    "plan_id": plan_id,
                    "direction": direction,
                }
            )
            continue

        # Simulate
        sim = _simulate_trade(
            direction=direction,
            entry_type=entry_type,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_1=target_1,
            target_2=target_2,
            invalidation_price=invalidation_price,
            time_stop_bars=time_stop_bars,
            candles_df=candles,
        )

        # Save to DB
        db.save_plan_result(
            plan_id, sim["result"], sim["pnl_percent"], sim["duration_hours"]
        )

        # Update status (ACTIVE stays PENDING for re-evaluation)
        if sim["result"] != "ACTIVE":
            db.update_plan_status(plan_id, sim["result"])

        exit_str = _fmt_price(sim["exit_price"]) if sim["exit_price"] else "n/a"
        print(
            f"  Result: {sim['result']} | PnL: {sim['pnl_percent']:+.2f}% | "
            f"Exit: {exit_str} | Duration: {sim['duration_hours']:.1f}h"
        )

        results.append(
            {**sim, "symbol": symbol, "plan_id": plan_id, "direction": direction}
        )

    _print_summary(results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Audit pending trading plan signals")
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help="Write output to log file (avoids Windows stdout buffering)",
    )
    args = parser.parse_args()

    if args.log:
        log_fh = open(args.log, "w", encoding="utf-8", buffering=1)
        sys.stdout = log_fh
        sys.stderr = log_fh

    run_audit()
