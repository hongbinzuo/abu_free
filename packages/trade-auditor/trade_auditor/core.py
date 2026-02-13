"""
trade_auditor.core — Pure bar-by-bar trade simulation engine.
No DB, no exchange API, no I/O. Only depends on pandas.
"""

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class SimResult:
    """Result of a trade simulation."""

    result: str  # STOP_LOSS, TARGET_1, TARGET_2, TIME_STOP, NOT_ENTERED, ACTIVE
    pnl_percent: float
    duration_hours: float
    exit_price: Optional[float]
    entry_bar_idx: Optional[int] = None
    exit_bar_idx: Optional[int] = None


def determine_same_bar_winner(bar, direction, stop_price, target_price):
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
    return "stop"


def simulate_trade(
    direction: str,
    entry_type: str,
    entry_price: float,
    stop_loss: float,
    target_1: float,
    target_2: float,
    candles_df: pd.DataFrame,
    invalidation_price: Optional[float] = None,
    time_stop_bars: int = 10,
) -> SimResult:
    """
    Bar-by-bar simulation of a trading plan against OHLCV candle data.

    Args:
        direction: "long" or "short"
        entry_type: "stop", "limit", or "market"
        entry_price: Planned entry price
        stop_loss: Stop loss price
        target_1: First target (scalp, ~1R)
        target_2: Second target (swing, measured move)
        candles_df: DataFrame with columns [open, high, low, close] indexed by timestamp
        invalidation_price: Price that invalidates the trade before entry
        time_stop_bars: Max bars in trade before time-based exit

    Returns:
        SimResult with outcome classification and PnL.
    """
    if candles_df.empty:
        return SimResult("NOT_ENTERED", 0.0, 0.0, None)

    entered = False
    entry_bar_idx = None
    actual_entry = entry_price
    entry_ts = None

    # Phase 1: Entry detection
    for i in range(len(candles_df)):
        bar = candles_df.iloc[i]
        ts = candles_df.index[i]

        # Check invalidation before entry
        if invalidation_price is not None:
            if direction == "long" and bar["low"] <= invalidation_price:
                return SimResult("NOT_ENTERED", 0.0, 0.0, None)
            if direction == "short" and bar["high"] >= invalidation_price:
                return SimResult("NOT_ENTERED", 0.0, 0.0, None)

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
        return SimResult("NOT_ENTERED", 0.0, 0.0, None)

    # Phase 2: Exit detection (from entry bar onward)
    bars_in_trade = 0
    for i in range(entry_bar_idx, len(candles_df)):
        bar = candles_df.iloc[i]
        bar_ts = candles_df.index[i]
        bars_in_trade += 1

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

        # Same-bar conflict
        if stop_hit and (t1_hit or t2_hit):
            target_check = target_2 if t2_hit else target_1
            winner = determine_same_bar_winner(bar, direction, stop_loss, target_check)
            if winner == "stop":
                return _make_result(
                    "STOP_LOSS",
                    direction,
                    actual_entry,
                    stop_loss,
                    entry_ts,
                    bar_ts,
                    entry_bar_idx,
                    i,
                )
            else:
                if t2_hit:
                    return _make_result(
                        "TARGET_2",
                        direction,
                        actual_entry,
                        target_2,
                        entry_ts,
                        bar_ts,
                        entry_bar_idx,
                        i,
                    )
                return _make_result(
                    "TARGET_1",
                    direction,
                    actual_entry,
                    target_1,
                    entry_ts,
                    bar_ts,
                    entry_bar_idx,
                    i,
                )

        if stop_hit or inv_hit:
            return _make_result(
                "STOP_LOSS",
                direction,
                actual_entry,
                stop_loss,
                entry_ts,
                bar_ts,
                entry_bar_idx,
                i,
            )

        if t2_hit:
            return _make_result(
                "TARGET_2",
                direction,
                actual_entry,
                target_2,
                entry_ts,
                bar_ts,
                entry_bar_idx,
                i,
            )

        if t1_hit:
            return _make_result(
                "TARGET_1",
                direction,
                actual_entry,
                target_1,
                entry_ts,
                bar_ts,
                entry_bar_idx,
                i,
            )

        if bars_in_trade >= time_stop_bars:
            return _make_result(
                "TIME_STOP",
                direction,
                actual_entry,
                bar["close"],
                entry_ts,
                bar_ts,
                entry_bar_idx,
                i,
            )

    # Exhausted candles — still in trade
    last_bar = candles_df.iloc[-1]
    last_ts = candles_df.index[-1]
    return _make_result(
        "ACTIVE",
        direction,
        actual_entry,
        last_bar["close"],
        entry_ts,
        last_ts,
        entry_bar_idx,
        len(candles_df) - 1,
    )


def _make_result(
    result, direction, entry_price, exit_price, entry_ts, exit_ts, entry_idx, exit_idx
):
    if direction == "long":
        pnl = (exit_price - entry_price) / entry_price * 100
    else:
        pnl = (entry_price - exit_price) / entry_price * 100
    duration = (exit_ts - entry_ts).total_seconds() / 3600
    return SimResult(
        result=result,
        pnl_percent=round(pnl, 4),
        duration_hours=round(duration, 2),
        exit_price=exit_price,
        entry_bar_idx=entry_idx,
        exit_bar_idx=exit_idx,
    )
