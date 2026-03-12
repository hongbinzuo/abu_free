from datetime import UTC, datetime

import pandas as pd

from gateio_index_data import (
    GATEIO_MAX_RECENT_BARS,
    clamp_since_dt_for_gateio,
    compute_since_dt,
    merge_candle_frames,
    normalize_ohlcv_frame,
    resolve_market,
)


def test_resolve_market_uses_us500_defaults():
    market = resolve_market(preset="us500")
    assert market.save_symbol == "US500"
    assert market.exchange_symbol == "SPX500/USDT:USDT"
    assert market.tick_size == 0.25


def test_compute_since_dt_prefers_latest_cached_with_overlap():
    latest = datetime(2026, 3, 12, 10, 0, 0)
    since = compute_since_dt(
        latest_cached_ts=latest,
        timeframe="5m",
        lookback_days=180,
        overlap_bars=2,
    )
    assert since == datetime(2026, 3, 12, 9, 50, 0)


def test_normalize_and_merge_deduplicates_ohlcv_rows():
    frame1 = normalize_ohlcv_frame(
        [
            [1773305100000, 1, 2, 0.5, 1.5, 10],
            [1773305400000, 1.5, 2.5, 1.4, 2.0, 11],
        ]
    )
    frame2 = normalize_ohlcv_frame(
        [
            [1773305400000, 9, 9, 9, 9, 99],
            [1773305700000, 2.0, 2.2, 1.8, 2.1, 12],
        ]
    )

    merged = merge_candle_frames(frame1, frame2)
    assert len(merged) == 3
    ts = pd.Timestamp(1773305400000, unit="ms")
    assert merged.loc[ts, "close"] == 9


def test_clamp_since_dt_for_gateio_limits_excessive_history():
    too_old = datetime(2020, 1, 1, 0, 0, 0)
    clamped, changed = clamp_since_dt_for_gateio(too_old, "5m")
    assert changed is True
    max_days = (GATEIO_MAX_RECENT_BARS - 1) * 5 / (60 * 24)
    age_days = (datetime.now(UTC).replace(tzinfo=None) - clamped).total_seconds() / 86400
    assert age_days <= max_days + 0.1
