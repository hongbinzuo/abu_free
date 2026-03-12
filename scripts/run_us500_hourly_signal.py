#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import DUCKDB_PATH
from db_manager import DBManager
from gateio_index_data import (
    compute_since_dt,
    create_gateio_exchange,
    ensure_market_available,
    fetch_ohlcv_history,
    resolve_market,
)
from us500_price_action import PriceActionConfig, generate_signals
from us500_signal_service import (
    DeliveryConfig,
    build_discord_message,
    build_markdown_report,
    load_json_state,
    save_json_state,
    select_recent_unposted_signals,
    signal_key,
)


def _load_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if key:
            out[key] = val
    return out


def _post_webhook(webhook_url: str, content: str) -> None:
    body = json.dumps({"content": content}).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        code = getattr(resp, "status", 200)
        if code < 200 or code >= 300:
            raise RuntimeError(f"discord webhook failed, status={code}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Update US500 data, generate recent signals, and optionally post to Discord."
    )
    parser.add_argument("--duckdb-path", default=str(DUCKDB_PATH))
    parser.add_argument("--timeframe", default="5m")
    parser.add_argument("--lookback-days", type=int, default=30)
    parser.add_argument("--signal-lookback-minutes", type=int, default=65)
    parser.add_argument("--max-signals-per-run", type=int, default=3)
    parser.add_argument("--state-path", default="data/us500_hourly_signal_state.json")
    parser.add_argument("--out-json", default="docs/us500_hourly_signal_latest.json")
    parser.add_argument("--out-md", default="docs/us500_hourly_signal_latest.md")
    parser.add_argument("--dotenv", default=".env")
    parser.add_argument("--webhook-env", default="DISCORD_US500_WEBHOOK_URL")
    parser.add_argument("--fallback-webhook-env", default="")
    parser.add_argument("--mention-env", default="DISCORD_US500_MENTION")
    parser.add_argument("--post", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-seconds", type=int, default=3600)
    parser.add_argument("--max-runs", type=int, default=0)
    return parser.parse_args()


def _resolve_webhook(args: argparse.Namespace) -> tuple[str, str]:
    dotenv_vals = _load_dotenv(Path(args.dotenv))
    webhook = os.getenv(args.webhook_env) or dotenv_vals.get(args.webhook_env, "")
    if not webhook and args.fallback_webhook_env:
        webhook = os.getenv(args.fallback_webhook_env) or dotenv_vals.get(
            args.fallback_webhook_env, ""
        )
    mention = os.getenv(args.mention_env) or dotenv_vals.get(args.mention_env, "")
    return webhook, mention


def _update_us500_candles(
    *,
    duckdb_path: str,
    timeframe: str,
    lookback_days: int,
) -> int:
    market = resolve_market(preset="us500")
    exchange = create_gateio_exchange()
    ensure_market_available(exchange, market.exchange_symbol)

    db = DBManager(db_path=duckdb_path)
    try:
        latest_cached = db.get_latest_candle_ts(market.save_symbol, timeframe)
        since_dt = compute_since_dt(
            latest_cached_ts=latest_cached,
            timeframe=timeframe,
            lookback_days=lookback_days,
        )
        candles = fetch_ohlcv_history(
            exchange,
            market.exchange_symbol,
            timeframe,
            since_dt,
            limit_per_call=1000,
        )
        if candles.empty:
            return 0
        db.save_candles(market.save_symbol, timeframe, candles)
        return len(candles)
    finally:
        db.close()


def _load_us500_candles(duckdb_path: str, timeframe: str):
    db = DBManager(db_path=duckdb_path)
    try:
        df = db.conn.execute(
            """
            SELECT timestamp, open, high, low, close, volume
            FROM candles
            WHERE symbol = 'US500' AND timeframe = ?
            ORDER BY timestamp ASC
            """,
            [timeframe],
        ).fetchdf()
    finally:
        db.close()
    if df.empty:
        return df
    df["timestamp"] = df["timestamp"].dt.tz_localize(None)
    return df


def run_once(args: argparse.Namespace) -> int:
    fetched_rows = _update_us500_candles(
        duckdb_path=args.duckdb_path,
        timeframe=args.timeframe,
        lookback_days=args.lookback_days,
    )
    candles = _load_us500_candles(args.duckdb_path, args.timeframe)
    if candles.empty:
        print("No US500 candles available in DuckDB.")
        return 1

    config = PriceActionConfig(source_timezone="UTC", session_timezone="America/New_York")
    signals = generate_signals(candles, config)

    state = load_json_state(args.state_path)
    delivery_config = DeliveryConfig(
        lookback_minutes=args.signal_lookback_minutes,
        max_signals_per_run=args.max_signals_per_run,
    )
    recent = select_recent_unposted_signals(signals, state, delivery_config)

    now = datetime.now(UTC).replace(tzinfo=None)
    payload = {
        "generated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "duckdb_path": args.duckdb_path,
        "timeframe": args.timeframe,
        "fetched_rows": fetched_rows,
        "candles_loaded": int(len(candles)),
        "signals_total": int(len(signals)),
        "signals_new": int(len(recent)),
        "signals": recent.to_dict(orient="records"),
    }

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    out_md.write_text(
        build_markdown_report(
            candles_count=len(candles),
            signals_df=signals,
            recent_df=recent,
            generated_at=now,
            state_path=args.state_path,
        ),
        encoding="utf-8",
    )

    print(
        f"US500 hourly signal run: fetched_rows={fetched_rows} candles={len(candles)} "
        f"signals_total={len(signals)} signals_new={len(recent)}"
    )

    if recent.empty:
        state["last_run_at"] = now.strftime("%Y-%m-%d %H:%M:%S")
        save_json_state(args.state_path, state)
        print("No new US500 signals in the recent window.")
        return 0

    delivered = False
    if args.post:
        webhook, mention = _resolve_webhook(args)
        if not webhook:
            print(
                f"skip discord post: missing webhook env `{args.webhook_env}`"
                + (
                    f" (fallback `{args.fallback_webhook_env}` also empty)"
                    if args.fallback_webhook_env
                    else ""
                )
            )
        else:
            content = build_discord_message(recent, mention=mention, market_label="US500")
            if args.dry_run:
                print(content)
            else:
                try:
                    _post_webhook(webhook, content)
                    print("Posted US500 signals to Discord.")
                    delivered = True
                except urllib.error.HTTPError as exc:
                    print(f"discord webhook http error: {exc.code} {exc.reason}")
                    return 1
                except urllib.error.URLError as exc:
                    print(f"discord webhook url error: {exc.reason}")
                    return 1
                except Exception as exc:
                    print(f"discord webhook error: {exc}")
                    return 1

    state["last_run_at"] = now.strftime("%Y-%m-%d %H:%M:%S")
    if delivered:
        posted_keys = list(state.get("posted_signal_keys", []))
        for row in recent.to_dict(orient="records"):
            key = signal_key(row)
            if key not in posted_keys:
                posted_keys.append(key)
        state["posted_signal_keys"] = posted_keys[-500:]
        state["last_signal_timestamp"] = pd.Timestamp(recent["timestamp"].max()).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    save_json_state(args.state_path, state)
    return 0


def main() -> int:
    args = parse_args()
    if not args.loop:
        return run_once(args)
    if args.interval_seconds <= 0:
        print("interval-seconds must be > 0")
        return 1

    run_count = 0
    while True:
        run_count += 1
        print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] US500 hourly signal loop run {run_count}")
        code = run_once(args)
        if code != 0:
            return code
        if args.max_runs > 0 and run_count >= args.max_runs:
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
