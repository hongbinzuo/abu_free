"""
Pattern geometry validators based on OHLC structure.

This module confirms whether a keyword-level pattern hint (e.g., "wedge")
is also supported by measurable chart geometry.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _calc_atr(df: pd.DataFrame, period: int = 14) -> float:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    tr = pd.concat(
        [(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    val = tr.rolling(period).mean().iloc[-1]
    if pd.isna(val) or val <= 0:
        fallback = (high - low).tail(period).mean()
        return float(fallback if not pd.isna(fallback) and fallback > 0 else 0.0)
    return float(val)


def _pivot_points(values: np.ndarray, window: int) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    highs: List[Tuple[int, float]] = []
    lows: List[Tuple[int, float]] = []
    n = len(values)
    if n < window * 2 + 1:
        return highs, lows

    for i in range(window, n - window):
        chunk = values[i - window : i + window + 1]
        v = values[i]
        if v == np.max(chunk):
            highs.append((i, float(v)))
        if v == np.min(chunk):
            lows.append((i, float(v)))
    return highs, lows


def _fit_line(points: List[Tuple[int, float]]) -> Tuple[float, float]:
    x = np.array([p[0] for p in points], dtype="float64")
    y = np.array([p[1] for p in points], dtype="float64")
    m, b = np.polyfit(x, y, 1)
    return float(m), float(b)


def _safe_ratio(numerator: float, denominator: float, default: float = 99.0) -> float:
    if denominator == 0:
        return default
    return float(numerator / denominator)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def detect_wedge_geometry(
    df: pd.DataFrame,
    lookback: int = 60,
    pivot_window: int = 3,
    min_touches: int = 2,
    convergence_threshold: float = 0.65,
    min_apex_bars: int = 5,
    max_apex_bars: int = 40,
    touch_atr_ratio: float = 0.3,
) -> Dict[str, object]:
    """
    Detect and score wedge geometry from OHLC candles.

    Returns a dict with:
      - confirmed (bool): geometry strong enough for trading use
      - wedge_type (str|None): rising_wedge / falling_wedge / None
      - breakout_direction (str|None): short / long / None
      - breakout_confirmed (bool)
      - geometry_score (float, 0-1)
      - evidence fields for debugging/reporting
    """
    if df is None or len(df) < max(lookback, 30):
        return {
            "confirmed": False,
            "wedge_type": None,
            "breakout_direction": None,
            "breakout_confirmed": False,
            "geometry_score": 0.0,
            "reason": "not_enough_data",
        }

    sub = df.tail(lookback).copy()
    highs = sub["high"].to_numpy(dtype="float64")
    lows = sub["low"].to_numpy(dtype="float64")
    closes = sub["close"].to_numpy(dtype="float64")
    n = len(sub)

    piv_h, piv_l = _pivot_points(highs, pivot_window)
    if len(piv_h) < 3 or len(piv_l) < 3:
        return {
            "confirmed": False,
            "wedge_type": None,
            "breakout_direction": None,
            "breakout_confirmed": False,
            "geometry_score": 0.0,
            "reason": "insufficient_pivots",
            "pivot_highs": len(piv_h),
            "pivot_lows": len(piv_l),
        }

    # Use recent pivots to emphasize current structure.
    piv_h = piv_h[-6:]
    piv_l = piv_l[-6:]
    m_up, b_up = _fit_line(piv_h)
    m_dn, b_dn = _fit_line(piv_l)

    x_start = 0
    x_end = n - 1
    upper_start = m_up * x_start + b_up
    lower_start = m_dn * x_start + b_dn
    upper_end = m_up * x_end + b_up
    lower_end = m_dn * x_end + b_dn
    width_start = upper_start - lower_start
    width_end = upper_end - lower_end

    if width_start <= 0 or width_end <= 0:
        return {
            "confirmed": False,
            "wedge_type": None,
            "breakout_direction": None,
            "breakout_confirmed": False,
            "geometry_score": 0.0,
            "reason": "invalid_channel_width",
            "width_start": float(width_start),
            "width_end": float(width_end),
        }

    convergence_ratio = _safe_ratio(width_end, width_start)

    if abs(m_up - m_dn) < 1e-12:
        bars_to_apex = 999.0
    else:
        apex_x = (b_dn - b_up) / (m_up - m_dn)
        bars_to_apex = float(apex_x - x_end)

    atr = _calc_atr(sub)
    tol = max(atr * touch_atr_ratio, closes[-1] * 0.0005)

    touches_up = sum(1 for x, y in piv_h if abs(y - (m_up * x + b_up)) <= tol)
    touches_dn = sum(1 for x, y in piv_l if abs(y - (m_dn * x + b_dn)) <= tol)

    wedge_type = None
    breakout_direction = None
    if m_up > 0 and m_dn > 0 and m_dn > m_up:
        wedge_type = "rising_wedge"
        breakout_direction = "short"
    elif m_up < 0 and m_dn < 0 and m_up < m_dn:
        wedge_type = "falling_wedge"
        breakout_direction = "long"

    if wedge_type is None:
        return {
            "confirmed": False,
            "wedge_type": None,
            "breakout_direction": None,
            "breakout_confirmed": False,
            "geometry_score": 0.0,
            "reason": "slope_pattern_not_wedge",
            "slope_up": m_up,
            "slope_down": m_dn,
            "convergence_ratio": convergence_ratio,
        }

    margin = max(0.15 * atr, closes[-1] * 0.001)
    lower_prev = m_dn * (x_end - 1) + b_dn
    lower_last = m_dn * x_end + b_dn
    upper_prev = m_up * (x_end - 1) + b_up
    upper_last = m_up * x_end + b_up

    if breakout_direction == "short":
        broke_prev = closes[-2] < lower_prev - margin
        broke_last = closes[-1] < lower_last - margin
        follow = closes[-1] < closes[-2]
        breakout_confirmed = broke_prev and follow or (broke_last and broke_prev)
    else:
        broke_prev = closes[-2] > upper_prev + margin
        broke_last = closes[-1] > upper_last + margin
        follow = closes[-1] > closes[-2]
        breakout_confirmed = broke_prev and follow or (broke_last and broke_prev)

    convergence_score = _clamp01((0.85 - convergence_ratio) / 0.5)
    touch_score = _clamp01(min(touches_up, touches_dn) / float(max(min_touches, 1)))
    if min_apex_bars <= bars_to_apex <= max_apex_bars:
        apex_score = 1.0
    else:
        # Soft-penalize distance from desired apex window.
        dist = min(abs(bars_to_apex - min_apex_bars), abs(bars_to_apex - max_apex_bars))
        apex_score = _clamp01(1.0 - dist / 30.0)
    breakout_score = 1.0 if breakout_confirmed else 0.25
    geometry_score = round(
        0.30 * convergence_score
        + 0.25 * touch_score
        + 0.20 * apex_score
        + 0.25 * breakout_score,
        3,
    )

    confirmed = (
        convergence_ratio <= convergence_threshold
        and touches_up >= min_touches
        and touches_dn >= min_touches
        and min_apex_bars <= bars_to_apex <= max_apex_bars
        and breakout_confirmed
        and geometry_score >= 0.55
    )

    return {
        "confirmed": bool(confirmed),
        "wedge_type": wedge_type,
        "breakout_direction": breakout_direction,
        "breakout_confirmed": bool(breakout_confirmed),
        "geometry_score": float(geometry_score),
        "reason": "ok" if confirmed else "threshold_not_met",
        "convergence_ratio": float(round(convergence_ratio, 4)),
        "bars_to_apex": float(round(bars_to_apex, 2)),
        "touches_upper": int(touches_up),
        "touches_lower": int(touches_dn),
        "slope_up": float(round(m_up, 8)),
        "slope_down": float(round(m_dn, 8)),
        "atr": float(round(atr, 10)),
        "breakout_margin": float(round(margin, 10)),
    }

