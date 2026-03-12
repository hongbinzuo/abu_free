#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
PKG = ROOT / "packages" / "trade-auditor"

for path in (SRC, PKG):
    p = str(path)
    if p not in sys.path:
        sys.path.insert(0, p)

from config import DUCKDB_PATH
from db_manager import DBManager
from us500_price_action import (
    PriceActionConfig,
    backtest_signals,
    generate_signals,
    summarize_by_hour,
    summarize_by_setup,
    summarize_trades,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest the US500 5m price action strategy on CSV or DuckDB candles."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", help="CSV path with timestamp,open,high,low,close,volume")
    source.add_argument("--duckdb-symbol", help="Symbol in DuckDB candles table")

    parser.add_argument("--duckdb-path", default=str(DUCKDB_PATH))
    parser.add_argument("--timeframe", default="5m")
    parser.add_argument("--tick-size", type=float, default=0.25)
    parser.add_argument("--target-r", type=float, default=1.5)
    parser.add_argument("--time-stop-bars", type=int, default=12)
    parser.add_argument("--max-ma-distance-ticks", type=float, default=5.0)
    parser.add_argument("--max-sr-distance-ticks", type=float, default=12.0)
    parser.add_argument("--min-volume-ratio", type=float, default=1.0)
    parser.add_argument("--require-volume-expansion", action="store_true")
    parser.add_argument(
        "--source-timezone",
        default="UTC",
        help="Timezone of source candle timestamps. Gate/DuckDB imports use UTC.",
    )
    parser.add_argument("--session-timezone", default="America/New_York")
    parser.add_argument("--fee-bps", type=float, default=0.0)
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument("--funding-bps-8h", type=float, default=0.0)
    parser.add_argument("--export-signals", default="")
    parser.add_argument("--export-trades", default="")
    parser.add_argument("--summary-json", default="")
    return parser.parse_args()


def load_from_duckdb(symbol: str, timeframe: str, db_path: str) -> pd.DataFrame:
    db = DBManager(db_path=db_path)
    try:
        frame = db.conn.execute(
            """
            SELECT timestamp, open, high, low, close, volume
            FROM candles
            WHERE symbol = ? AND timeframe = ?
            ORDER BY timestamp ASC
            """,
            [symbol, timeframe],
        ).fetchdf()
    finally:
        db.close()

    if frame.empty:
        raise SystemExit(
            f"No candles found for symbol={symbol!r} timeframe={timeframe!r} in {db_path}"
        )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def load_candles(args: argparse.Namespace) -> pd.DataFrame:
    if args.csv:
        frame = pd.read_csv(args.csv)
        if "timestamp" not in frame.columns:
            raise SystemExit("CSV must contain a timestamp column.")
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        return frame
    return load_from_duckdb(args.duckdb_symbol, args.timeframe, args.duckdb_path)


def build_config(args: argparse.Namespace) -> PriceActionConfig:
    return PriceActionConfig(
        tick_size=args.tick_size,
        target_r=args.target_r,
        time_stop_bars=args.time_stop_bars,
        max_ma_distance_ticks=args.max_ma_distance_ticks,
        max_sr_distance_ticks=args.max_sr_distance_ticks,
        min_volume_ratio=args.min_volume_ratio,
        require_volume_expansion=args.require_volume_expansion,
        source_timezone=args.source_timezone,
        session_timezone=args.session_timezone,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        funding_bps_8h=args.funding_bps_8h,
    )


def print_table(title: str, frame: pd.DataFrame) -> None:
    print()
    print(title)
    print("-" * len(title))
    if frame.empty:
        print("(empty)")
        return
    print(frame.to_string(index=False))


def main() -> int:
    args = parse_args()
    candles = load_candles(args)
    config = build_config(args)

    signals = generate_signals(candles, config)
    trades = backtest_signals(candles, signals, config)
    summary = summarize_trades(trades)
    by_setup = summarize_by_setup(trades)
    by_hour = summarize_by_hour(trades, config)

    print("US500 5m price action backtest")
    print("==============================")
    print(f"candles={len(candles)} signals={len(signals)} trades={summary['trades']}")
    print(
        "win_rate={win_rate:.2%} avg_r={avg_pnl_r:+.3f} total_r={total_pnl_r:+.3f} "
        "pf={profit_factor:.2f} max_dd_r={max_drawdown_r:.3f}".format(**summary)
    )

    print_table("By setup", by_setup)
    print_table("By hour (ET)", by_hour)

    if args.export_signals:
        signals.to_csv(args.export_signals, index=False)
        print(f"\nSignals exported to {args.export_signals}")
    if args.export_trades:
        trades.to_csv(args.export_trades, index=False)
        print(f"Trades exported to {args.export_trades}")
    if args.summary_json:
        payload = {
            "summary": summary,
            "by_setup": by_setup.to_dict(orient="records"),
            "by_hour": by_hour.to_dict(orient="records"),
        }
        Path(args.summary_json).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Summary exported to {args.summary_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
