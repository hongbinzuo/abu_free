#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import DUCKDB_PATH
from db_manager import DBManager
from gateio_index_data import (
    MARKET_PRESETS,
    clamp_since_dt_for_gateio,
    compute_since_dt,
    create_gateio_exchange,
    ensure_market_available,
    fetch_ohlcv_history,
    resolve_market,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import Gate.io TRADFi/swap index candles into DuckDB."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(MARKET_PRESETS),
        default="us500",
        help="Named market preset to import.",
    )
    parser.add_argument(
        "--exchange-symbol",
        default="",
        help="Override preset exchange symbol, e.g. SPX500/USDT:USDT",
    )
    parser.add_argument(
        "--save-symbol",
        default="",
        help="Symbol name to store in DuckDB, e.g. US500",
    )
    parser.add_argument("--timeframe", default="5m")
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=180,
        help="Used for first import when no cached candles exist.",
    )
    parser.add_argument(
        "--limit-per-call",
        type=int,
        default=1000,
        help="OHLCV rows per exchange request.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Cap number of requests for testing. 0 means unlimited.",
    )
    parser.add_argument(
        "--fresh-start",
        action="store_true",
        help="Ignore cached latest candle and backfill from lookback-days again.",
    )
    parser.add_argument(
        "--save-exchange-symbol-too",
        action="store_true",
        help="Also save a duplicate copy under the raw exchange symbol.",
    )
    parser.add_argument("--duckdb-path", default=str(DUCKDB_PATH))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    market = resolve_market(
        preset=args.preset,
        exchange_symbol=args.exchange_symbol or None,
        save_symbol=args.save_symbol or None,
    )

    exchange = create_gateio_exchange()
    ensure_market_available(exchange, market.exchange_symbol)

    db = DBManager(db_path=args.duckdb_path)
    try:
        latest_cached = None
        if not args.fresh_start:
            latest_cached = db.get_latest_candle_ts(market.save_symbol, args.timeframe)

        since_dt = compute_since_dt(
            latest_cached_ts=latest_cached,
            timeframe=args.timeframe,
            lookback_days=args.lookback_days,
        )
        since_dt, was_clamped = clamp_since_dt_for_gateio(since_dt, args.timeframe)
        if was_clamped:
            print(
                "Requested lookback exceeds Gate.io recent-candle limit; "
                f"clamped start to {since_dt} for timeframe {args.timeframe}."
            )
        candles = fetch_ohlcv_history(
            exchange,
            market.exchange_symbol,
            args.timeframe,
            since_dt,
            limit_per_call=args.limit_per_call,
            max_batches=args.max_batches,
        )
        if candles.empty:
            print("No candles fetched.")
            return 1

        db.save_candles(market.save_symbol, args.timeframe, candles)
        if args.save_exchange_symbol_too and market.exchange_symbol != market.save_symbol:
            db.save_candles(market.exchange_symbol, args.timeframe, candles)

        stored = db.get_candles(market.save_symbol, args.timeframe, limit=5)
        count = db.conn.execute(
            """
            SELECT COUNT(*)
            FROM candles
            WHERE symbol = ? AND timeframe = ?
            """,
            [market.save_symbol, args.timeframe],
        ).fetchone()[0]

        print("Gate.io index import complete")
        print("===========================")
        print(f"preset={market.name}")
        print(f"exchange_symbol={market.exchange_symbol}")
        print(f"save_symbol={market.save_symbol}")
        print(f"timeframe={args.timeframe}")
        print(f"fetched_rows={len(candles)}")
        print(f"stored_rows={count}")
        print(
            f"range={pd.Timestamp(candles.index.min())} -> {pd.Timestamp(candles.index.max())}"
        )
        if not stored.empty:
            print()
            print("Latest stored candles")
            print("--------------------")
            print(stored.tail(5).reset_index().to_string(index=False))
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
