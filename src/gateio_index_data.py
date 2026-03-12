from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Iterable

import ccxt
import pandas as pd

from time_utils import drop_unclosed_bars, timeframe_to_timedelta


@dataclass(frozen=True)
class MarketPreset:
    name: str
    save_symbol: str
    exchange_symbol: str
    tick_size: float
    default_timeframe: str = "5m"


MARKET_PRESETS: dict[str, MarketPreset] = {
    "us500": MarketPreset(
        name="us500",
        save_symbol="US500",
        exchange_symbol="SPX500/USDT:USDT",
        tick_size=0.25,
    ),
    "nas100": MarketPreset(
        name="nas100",
        save_symbol="NAS100",
        exchange_symbol="NAS100/USDT:USDT",
        tick_size=0.25,
    ),
    "us30": MarketPreset(
        name="us30",
        save_symbol="US30",
        exchange_symbol="US30/USDT:USDT",
        tick_size=1.0,
    ),
}

GATEIO_MAX_RECENT_BARS = 10000


def create_gateio_exchange() -> ccxt.gateio:
    return ccxt.gateio(
        {
            "enableRateLimit": True,
            "timeout": 30000,
            "options": {"defaultType": "swap"},
        }
    )


def resolve_market(
    preset: str | None = None,
    exchange_symbol: str | None = None,
    save_symbol: str | None = None,
) -> MarketPreset:
    if preset:
        key = preset.strip().lower()
        if key not in MARKET_PRESETS:
            raise ValueError(
                f"Unknown preset {preset!r}. Available: {', '.join(sorted(MARKET_PRESETS))}"
            )
        item = MARKET_PRESETS[key]
        return MarketPreset(
            name=item.name,
            save_symbol=save_symbol or item.save_symbol,
            exchange_symbol=exchange_symbol or item.exchange_symbol,
            tick_size=item.tick_size,
            default_timeframe=item.default_timeframe,
        )

    if not exchange_symbol:
        raise ValueError("Either preset or exchange_symbol is required.")

    cleaned = exchange_symbol.strip()
    inferred_save = save_symbol or cleaned.split("/")[0]
    return MarketPreset(
        name=inferred_save.lower(),
        save_symbol=inferred_save,
        exchange_symbol=cleaned,
        tick_size=0.25,
    )


def ensure_market_available(exchange: ccxt.Exchange, exchange_symbol: str) -> None:
    exchange.load_markets()
    if exchange_symbol not in exchange.markets:
        raise ValueError(f"Exchange symbol not found on Gate.io swap: {exchange_symbol}")


def _utc_now_naive() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def clamp_since_dt_for_gateio(since_dt: datetime, timeframe: str) -> tuple[datetime, bool]:
    delta = timeframe_to_timedelta(timeframe)
    max_span = delta * max(GATEIO_MAX_RECENT_BARS - 1, 1)
    earliest = _utc_now_naive() - max_span
    cleaned = pd.Timestamp(since_dt).to_pydatetime().replace(tzinfo=None)
    if cleaned < earliest:
        return earliest, True
    return cleaned, False


def compute_since_dt(
    *,
    latest_cached_ts: datetime | None,
    timeframe: str,
    lookback_days: int,
    overlap_bars: int = 2,
) -> datetime:
    delta = timeframe_to_timedelta(timeframe)
    if latest_cached_ts is not None:
        latest = pd.Timestamp(latest_cached_ts).to_pydatetime().replace(tzinfo=None)
        return latest - delta * max(overlap_bars, 0)
    return _utc_now_naive() - timedelta(days=lookback_days)


def normalize_ohlcv_frame(rows: Iterable[Iterable[float]]) -> pd.DataFrame:
    frame = pd.DataFrame(
        list(rows), columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms")
    frame = frame.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    frame = frame.set_index("timestamp")
    return frame[["open", "high", "low", "close", "volume"]]


def merge_candle_frames(*frames: pd.DataFrame) -> pd.DataFrame:
    non_empty = [frame for frame in frames if frame is not None and not frame.empty]
    if not non_empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    merged = pd.concat(non_empty)
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged


def fetch_ohlcv_history(
    exchange: ccxt.Exchange,
    exchange_symbol: str,
    timeframe: str,
    since_dt: datetime,
    *,
    until_dt: datetime | None = None,
    limit_per_call: int = 1000,
    max_batches: int = 0,
) -> pd.DataFrame:
    delta = timeframe_to_timedelta(timeframe)
    delta_ms = int(delta.total_seconds() * 1000)
    current_since_ms = int(pd.Timestamp(since_dt).timestamp() * 1000)
    until_ms = int(pd.Timestamp(until_dt or _utc_now_naive()).timestamp() * 1000)
    batches: list[pd.DataFrame] = []
    seen_last_ts_ms: int | None = None
    batch_count = 0

    while current_since_ms < until_ms:
        batch_count += 1
        rows = exchange.fetch_ohlcv(
            exchange_symbol,
            timeframe,
            since=current_since_ms,
            limit=limit_per_call,
        )
        if not rows:
            break

        frame = normalize_ohlcv_frame(rows)
        if frame.empty:
            break

        batches.append(frame)
        last_ts_ms = int(pd.Timestamp(frame.index[-1]).timestamp() * 1000)
        if seen_last_ts_ms is not None and last_ts_ms <= seen_last_ts_ms:
            break
        seen_last_ts_ms = last_ts_ms

        if last_ts_ms + delta_ms >= until_ms:
            break
        if max_batches > 0 and batch_count >= max_batches:
            break
        current_since_ms = last_ts_ms + delta_ms

    merged = merge_candle_frames(*batches)
    if merged.empty:
        return merged
    return drop_unclosed_bars(merged, timeframe, min_rows=2)
