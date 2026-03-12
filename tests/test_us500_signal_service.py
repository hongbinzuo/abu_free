from datetime import UTC, datetime

import pandas as pd

from us500_signal_service import (
    DeliveryConfig,
    build_discord_message,
    select_recent_unposted_signals,
    signal_key,
)


def _signals_frame():
    return pd.DataFrame(
        [
            {
                "timestamp": "2026-03-12 08:00:00",
                "direction": "long",
                "setup": "breakout",
                "entry_price": 6750.0,
                "stop_price": 6745.0,
                "target_price": 6757.5,
                "quality_score": 0.68,
                "pullback_bars": 3,
                "volume_ratio": 1.2,
                "ma_distance_ticks": 3.0,
                "sr_distance_ticks": 6.0,
            },
            {
                "timestamp": "2026-03-12 08:45:00",
                "direction": "short",
                "setup": "micro_channel",
                "entry_price": 6738.0,
                "stop_price": 6742.0,
                "target_price": 6732.0,
                "quality_score": 0.74,
                "pullback_bars": 4,
                "volume_ratio": 1.4,
                "ma_distance_ticks": 2.0,
                "sr_distance_ticks": 5.0,
            },
        ]
    )


def test_select_recent_unposted_signals_filters_old_and_posted():
    signals = _signals_frame()
    posted_key = signal_key(signals.iloc[0].to_dict())
    selected = select_recent_unposted_signals(
        signals,
        state={"posted_signal_keys": [posted_key]},
        config=DeliveryConfig(lookback_minutes=65, max_signals_per_run=3),
        now_utc=datetime(2026, 3, 12, 9, 0, 0, tzinfo=UTC).replace(tzinfo=None),
    )
    assert len(selected) == 1
    assert selected.iloc[0]["setup"] == "micro_channel"


def test_build_discord_message_mentions_us500_only():
    signals = _signals_frame().tail(1)
    content = build_discord_message(signals, mention="@here", market_label="US500")
    assert "@here" in content
    assert "US500 Hourly Signals" in content
    assert "micro_channel" in content
