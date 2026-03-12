from datetime import datetime

import pandas as pd

from us500_price_action import (
    PriceActionConfig,
    backtest_signals,
    generate_signals,
    prepare_features,
    summarize_trades,
)


def _base_config(**overrides):
    config = PriceActionConfig(
        tick_size=0.25,
        target_r=1.0,
        time_stop_bars=6,
        min_volume_ratio=1.0,
        require_volume_expansion=False,
        source_timezone="America/New_York",
    )
    values = {**config.__dict__, **overrides}
    return PriceActionConfig(**values)


def test_prepare_features_flags_strong_breakout():
    idx = pd.date_range("2026-03-10 10:10:00", periods=5, freq="5min")
    frame = pd.DataFrame(
        {
            "open": [101.8, 101.6, 101.4, 101.2, 101.0],
            "high": [102.0, 101.8, 101.6, 101.4, 101.9],
            "low": [101.4, 101.2, 101.0, 100.9, 101.0],
            "close": [101.6, 101.4, 101.2, 101.0, 101.85],
            "volume": [100, 110, 120, 115, 180],
        },
        index=idx,
    )

    features = prepare_features(frame, _base_config())
    assert bool(features.iloc[-1]["strong_breakout_up"])
    assert int(features.iloc[-1]["pullback_bars_long"]) >= 3


def test_generate_signals_respects_1010_filter():
    idx = pd.to_datetime(
        [
            datetime(2026, 3, 10, 10, 0),
            datetime(2026, 3, 10, 10, 5),
            datetime(2026, 3, 10, 10, 10),
            datetime(2026, 3, 10, 10, 15),
            datetime(2026, 3, 10, 10, 20),
        ]
    )
    frame = pd.DataFrame(
        {
            "open": [101.8, 101.6, 101.4, 101.2, 101.0],
            "high": [102.0, 101.8, 101.6, 101.4, 101.9],
            "low": [101.4, 101.2, 101.0, 100.9, 101.0],
            "close": [101.6, 101.4, 101.2, 101.0, 101.85],
            "volume": [100, 110, 120, 115, 180],
        },
        index=idx,
    )

    signals = generate_signals(frame, _base_config())
    assert len(signals) == 1
    assert signals.iloc[0]["timestamp"] == pd.Timestamp("2026-03-10 10:20:00")


def test_backtest_signals_produces_profitable_trade():
    idx = pd.date_range("2026-03-10 10:10:00", periods=10, freq="5min")
    frame = pd.DataFrame(
        {
            "open": [101.8, 101.6, 101.4, 101.2, 101.0, 101.7, 102.2, 102.8, 103.1, 103.2],
            "high": [102.0, 101.8, 101.6, 101.4, 101.9, 102.4, 103.0, 103.6, 104.2, 104.6],
            "low": [101.4, 101.2, 101.0, 100.9, 101.0, 101.4, 101.9, 102.5, 102.9, 103.0],
            "close": [101.6, 101.4, 101.2, 101.0, 101.85, 102.2, 102.8, 103.3, 104.0, 104.4],
            "volume": [100, 110, 120, 115, 180, 190, 170, 160, 150, 145],
        },
        index=idx,
    )

    config = _base_config()
    signals = generate_signals(frame, config)
    trades = backtest_signals(frame, signals, config)
    summary = summarize_trades(trades)

    assert len(signals) == 1
    assert len(trades) == 1
    assert trades.iloc[0]["pnl_r"] > 0
    assert summary["win_rate"] == 1.0
