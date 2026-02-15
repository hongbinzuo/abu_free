"""
Signal Audit CLI — replay candle data against pending trading plans.
Uses trade_auditor.core for simulation logic.
"""

import sys
import time
from collections import Counter
from datetime import datetime, timedelta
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
TERMINAL_RESULTS = {"STOP_LOSS", "TARGET_1", "TARGET_2", "TIME_STOP", "INVALID"}

db = None
exchange = ccxt.gateio(
    {
        "enableRateLimit": True,
        "timeout": 30000,
        "options": {"defaultType": "swap"},
    }
)


def _get_db():
    global db
    if db is None or db.conn is None:
        db = DBManager(DUCKDB_PATH)
    return db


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


def _timeframe_delta(timeframe):
    if timeframe.endswith("m"):
        return timedelta(minutes=int(timeframe[:-1]))
    if timeframe.endswith("h"):
        return timedelta(hours=int(timeframe[:-1]))
    if timeframe.endswith("d"):
        return timedelta(days=int(timeframe[:-1]))
    return timedelta(hours=1)


def _adjust_created_at_for_data_lag(created_at, latest_ts, timeframe):
    """
    Guard against timezone-offset drift between plan.created_at and candle timestamps.
    If created_at is far ahead of latest candle, shift back by ~8h (common local-vs-UTC drift).
    """
    if latest_ts is None or created_at is None:
        return created_at

    tf = _timeframe_delta(timeframe)
    drift = created_at - latest_ts
    if drift <= tf:
        return created_at

    # Typical local/UTC drift; adjust to recover the correct signal window.
    if timedelta(hours=6) <= drift <= timedelta(hours=12):
        adjusted = created_at - timedelta(hours=8)
        return min(adjusted, latest_ts - tf)

    # If absurdly ahead, fall back to a conservative recent window.
    if drift > timedelta(hours=12):
        return latest_ts - tf * 2

    return created_at


def _fetch_candles_since(symbol, timeframe, since_dt):
    """Fetch candles with DB cache, only fetch missing tail from exchange."""
    dbm = _get_db()
    cached = dbm.get_candles_since(symbol, timeframe, since_dt)
    latest_ts = dbm.get_latest_candle_ts(symbol, timeframe)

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
        dbm.save_candles(symbol, timeframe, new_df)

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
    resolved = [
        r for r in results if r["result"] not in ("NOT_ENTERED", "ACTIVE", "INVALID")
    ]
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
        "INVALID",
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


def _mark_invalid_plan(dbm, plan_id, symbol, direction, reason, results):
    """Mark an unevaluable plan as INVALID so it won't stay PENDING forever."""
    print(f"  Marking INVALID: {reason}")
    dbm.save_plan_result(plan_id, "INVALID", 0.0, 0.0)
    dbm.update_plan_status(plan_id, "INVALID")
    results.append(
        {
            "result": "INVALID",
            "pnl_percent": 0.0,
            "duration_hours": 0.0,
            "symbol": symbol,
            "plan_id": plan_id,
            "direction": direction,
        }
    )


def run_audit():
    print(f"{_ts()} Loading pending trading plans...")
    dbm = _get_db()
    try:
        plans_df = dbm.get_pending_plans()

        if plans_df.empty:
            print(f"{_ts()} No pending plans found.")
            return

        evaluated_ids = dbm.get_evaluated_plan_ids()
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
            latest_cached = dbm.get_latest_candle_ts(symbol, TIMEFRAME)
            normalized_created_at = _adjust_created_at_for_data_lag(
                created_at, latest_cached, TIMEFRAME
            )
            if normalized_created_at != created_at:
                print(
                    f"  Adjusted created_at for timezone drift: "
                    f"{created_at} -> {normalized_created_at}"
                )
                created_at = normalized_created_at

            if any(v is None for v in [entry_price, stop_loss, target_1]):
                _mark_invalid_plan(
                    dbm,
                    plan_id,
                    symbol,
                    direction,
                    "missing price data",
                    results,
                )
                continue
            if target_2 is None:
                target_2 = target_1
            if symbol not in exchange.markets:
                _mark_invalid_plan(
                    dbm,
                    plan_id,
                    symbol,
                    direction,
                    f"{symbol} not found on exchange",
                    results,
                )
                continue

            try:
                candles = _fetch_candles_since(symbol, TIMEFRAME, created_at)
            except Exception as e:
                print(f"  Error fetching candles: {e}")
                continue

            if candles.empty or len(candles) < 2:
                print(f"  Not enough data yet, stays ACTIVE")
                dbm.save_plan_result(plan_id, "ACTIVE", 0.0, 0.0)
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

            dbm.save_plan_result(plan_id, sim.result, sim.pnl_percent, sim.duration_hours)
            # Keep NOT_ENTERED as PENDING so it can be reevaluated on future bars.
            if sim.result in TERMINAL_RESULTS:
                dbm.update_plan_status(plan_id, sim.result)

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
    finally:
        dbm.close()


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
