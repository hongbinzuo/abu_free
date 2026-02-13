"""
Signal Audit CLI — replay candle data against pending trading plans.
Uses trade_auditor.core for simulation logic.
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

from trade_auditor.core import simulate_trade

# --- Shared instances ---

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
    s = f"{value:.10f}"
    return s.rstrip("0").rstrip(".")


def _parse_price(value):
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
        except ccxt.ExchangeError:
            raise
    raise last_error


def _fetch_candles_since(symbol, timeframe, since_dt):
    """Fetch candles with DB cache, only fetch missing tail from exchange."""
    cached = db.get_candles_since(symbol, timeframe, since_dt)
    latest_ts = db.get_latest_candle_ts(symbol, timeframe)

    if latest_ts is not None:
        fetch_since_ms = int(latest_ts.timestamp() * 1000) + 1
    else:
        fetch_since_ms = int(since_dt.timestamp() * 1000)

    now_ms = int(datetime.now().timestamp() * 1000)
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

    if new_ohlcv:
        new_df = pd.DataFrame(
            new_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms")
        new_df.set_index("timestamp", inplace=True)
        new_df = new_df[~new_df.index.duplicated(keep="last")]
        db.save_candles(symbol, timeframe, new_df)

        if not cached.empty:
            combined = pd.concat([cached, new_df])
            combined = combined[~combined.index.duplicated(keep="last")]
            return combined.sort_index()
        return new_df.sort_index()

    return cached


def _print_summary(results):
    total = len(results)
    if total == 0:
        print(f"\n{_ts()} No plans evaluated.")
        return

    by_result = Counter(r["result"] for r in results)
    resolved = [r for r in results if r["result"] not in ("NOT_ENTERED", "ACTIVE")]
    wins = [r for r in resolved if r["result"] in ("TARGET_1", "TARGET_2")]
    losses = [r for r in resolved if r["result"] == "STOP_LOSS"]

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

        entry_price = _parse_price(row["entry_price"])
        stop_loss = _parse_price(row["stop_loss"])
        target_1 = _parse_price(row["target_price"])
        target_2 = _parse_price(row["target_2"])
        invalidation_price = row.get("invalidation_price")
        try:
            if invalidation_price is None or pd.isna(invalidation_price):
                invalidation_price = None
        except (TypeError, ValueError):
            invalidation_price = None
        time_stop_bars = row.get("time_stop_bars")
        try:
            if time_stop_bars is None or pd.isna(time_stop_bars):
                time_stop_bars = 10
            else:
                time_stop_bars = int(time_stop_bars)
        except (TypeError, ValueError):
            time_stop_bars = 10
        direction = row["direction"]
        entry_type = row.get("entry_type")
        try:
            if entry_type is None or pd.isna(entry_type):
                entry_type = "stop"
        except (TypeError, ValueError):
            entry_type = "stop"
        created_at = pd.Timestamp(row["created_at"]).to_pydatetime()

        if any(v is None for v in [entry_price, stop_loss, target_1]):
            print(f"  Skipping: missing price data")
            continue
        if target_2 is None:
            target_2 = target_1
        if symbol not in exchange.markets:
            print(f"  Skipping: {symbol} not found on exchange")
            continue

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

        # Core simulation via trade_auditor package
        sim = simulate_trade(
            direction=direction,
            entry_type=entry_type,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_1=target_1,
            target_2=target_2,
            candles_df=candles,
            invalidation_price=invalidation_price,
            time_stop_bars=time_stop_bars,
        )

        db.save_plan_result(plan_id, sim.result, sim.pnl_percent, sim.duration_hours)
        if sim.result != "ACTIVE":
            db.update_plan_status(plan_id, sim.result)

        exit_str = _fmt_price(sim.exit_price) if sim.exit_price else "n/a"
        print(
            f"  Result: {sim.result} | PnL: {sim.pnl_percent:+.2f}% | "
            f"Exit: {exit_str} | Duration: {sim.duration_hours:.1f}h"
        )

        results.append(
            {
                "result": sim.result,
                "pnl_percent": sim.pnl_percent,
                "duration_hours": sim.duration_hours,
                "symbol": symbol,
                "plan_id": plan_id,
                "direction": direction,
            }
        )

    _print_summary(results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Audit pending trading plan signals")
    parser.add_argument(
        "--log", type=str, default=None, help="Write output to log file"
    )
    args = parser.parse_args()

    if args.log:
        log_fh = open(args.log, "w", encoding="utf-8", buffering=1)
        sys.stdout = log_fh
        sys.stderr = log_fh

    run_audit()
