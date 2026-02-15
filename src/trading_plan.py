"""
Trading Plan Module - Structure-based, scored trading plans.
Replaces the mechanical generate_trade_setup() with Brooks/方方土 methodology.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from config import ACCOUNT_SIZE, DEFAULT_RISK_PCT, MIN_PLAN_SCORE
from pattern_geometry import detect_wedge_geometry

# --- Data Structures ---


@dataclass
class MarketStructure:
    cycle: str  # breakout / tight_channel / broad_channel / trading_range
    htf_trend: str  # bullish / bearish / neutral
    cycle_position: str  # early / middle / exhaustive
    trend_strength: float  # 0-1


@dataclass
class KeyLevels:
    ema_20: float
    ema_50: float
    ema_100: float
    ema_200: float
    support_levels: list = field(default_factory=list)
    resistance_levels: list = field(default_factory=list)
    swing_high: float = 0.0
    swing_low: float = 0.0


@dataclass
class ExecutionPlan:
    direction: str  # long / short
    entry_type: str  # stop / limit / market
    entry_price: float
    stop_loss: float
    target_1: float  # scalp
    target_2: float  # swing (measured move)
    risk_reward_1: float
    risk_reward_2: float
    stop_reason: str = ""
    target_reason: str = ""


@dataclass
class RiskParams:
    risk_pct: float
    position_size_usd: float
    position_size_contracts: float
    max_loss_usd: float


@dataclass
class Invalidation:
    price_level: float
    price_direction: str  # below / above
    structure_condition: str
    time_stop_bars: int
    reason: str


@dataclass
class TradingPlan:
    symbol: str
    timeframe: str
    timestamp: datetime
    structure: MarketStructure
    levels: KeyLevels
    execution: ExecutionPlan
    risk: RiskParams
    invalidation: Invalidation
    score: float
    probability: float
    visual_matches: list = field(default_factory=list)
    knowledge_rules: list = field(default_factory=list)
    geometry: dict = field(default_factory=dict)
    analysis_summary: str = ""

    def to_dict(self):
        return asdict(self)


# --- Helper Functions ---


def _calc_atr(df, period=14):
    high, low, close = df["high"], df["low"], df["close"]
    tr = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean().iloc[-1]


def _find_pivots(series, lookback=5):
    """Find local highs and lows."""
    highs, lows = [], []
    vals = series.values
    for i in range(lookback, len(vals) - lookback):
        if vals[i] == max(vals[i - lookback : i + lookback + 1]):
            highs.append(vals[i])
        if vals[i] == min(vals[i - lookback : i + lookback + 1]):
            lows.append(vals[i])
    return highs, lows


def _cluster_levels(values, threshold):
    """Cluster nearby price levels into zones."""
    if not values:
        return []
    sorted_vals = sorted(values)
    clusters = [[sorted_vals[0]]]
    for v in sorted_vals[1:]:
        if v - clusters[-1][-1] <= threshold:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [sum(c) / len(c) for c in clusters]


# --- Core Functions ---


def analyze_structure(df, htf_df=None):
    """Classify market cycle, HTF trend, and cycle position."""
    close = df["close"]
    ema20 = close.ewm(span=20).mean()
    atr = _calc_atr(df)

    # EMA20 slope over last 20 bars
    if len(ema20) >= 20:
        slope = (ema20.iloc[-1] - ema20.iloc[-20]) / ema20.iloc[-20]
    else:
        slope = 0.0

    # Count bars above/below EMA20 in last 20
    recent = df.tail(20)
    above = (recent["close"] > ema20.tail(20)).sum()
    below = 20 - above

    # Max pullback depth relative to ATR
    diffs = (recent["close"] - ema20.tail(20)).abs()
    max_pullback = diffs.max() / atr if atr > 0 else 0

    # Classify cycle
    slope_abs = abs(slope)
    if slope_abs > 0.03 and (above >= 17 or below >= 17):
        cycle = "breakout"
    elif slope_abs > 0.01 and max_pullback < 1.5:
        cycle = "tight_channel"
    elif slope_abs > 0.005:
        cycle = "broad_channel"
    else:
        cycle = "trading_range"

    # HTF trend
    htf_trend = "neutral"
    if htf_df is not None and len(htf_df) >= 50:
        htf_close = htf_df["close"]
        htf_ema50 = htf_close.ewm(span=50).mean().iloc[-1]
        htf_ema200 = (
            htf_close.ewm(span=200).mean().iloc[-1] if len(htf_df) >= 200 else htf_ema50
        )
        htf_price = htf_close.iloc[-1]
        if htf_price > htf_ema50 and htf_ema50 > htf_ema200:
            htf_trend = "bullish"
        elif htf_price < htf_ema50 and htf_ema50 < htf_ema200:
            htf_trend = "bearish"

    # Cycle position: check for climax bars and wedge count
    last5 = df.tail(5)
    body_sizes = (last5["close"] - last5["open"]).abs()
    avg_body = body_sizes.mean()
    max_body = body_sizes.max()
    has_climax = max_body > 2 * avg_body if avg_body > 0 else False

    if cycle in ("breakout",) and len(df) < 30:
        cycle_position = "early"
    elif has_climax:
        cycle_position = "exhaustive"
    else:
        cycle_position = "middle"

    trend_strength = min(slope_abs / 0.03, 1.0)

    return MarketStructure(
        cycle=cycle,
        htf_trend=htf_trend,
        cycle_position=cycle_position,
        trend_strength=round(trend_strength, 2),
    )


def find_key_levels(df):
    """Find EMAs, support/resistance, and swing levels."""
    close = df["close"]
    atr = _calc_atr(df)
    price = close.iloc[-1]

    ema_20 = close.ewm(span=20).mean().iloc[-1]
    ema_50 = close.ewm(span=50).mean().iloc[-1]
    ema_100 = close.ewm(span=100).mean().iloc[-1] if len(df) >= 100 else ema_50
    ema_200 = close.ewm(span=200).mean().iloc[-1] if len(df) >= 200 else ema_100

    swing_high = df["high"].rolling(20).max().iloc[-1]
    swing_low = df["low"].rolling(20).min().iloc[-1]

    # Find pivot-based S/R
    pivot_highs, pivot_lows = _find_pivots(close)
    threshold = atr * 0.5

    all_supports = _cluster_levels([l for l in pivot_lows if l < price], threshold)
    all_resists = _cluster_levels([h for h in pivot_highs if h > price], threshold)

    return KeyLevels(
        ema_20=round(ema_20, 8),
        ema_50=round(ema_50, 8),
        ema_100=round(ema_100, 8),
        ema_200=round(ema_200, 8),
        support_levels=sorted(all_supports),
        resistance_levels=sorted(all_resists),
        swing_high=swing_high,
        swing_low=swing_low,
    )


def calculate_measured_move(pattern, levels, price, direction):
    """Calculate measured move target based on pattern type."""
    if pattern == "double bottom" and direction == "long":
        if levels.resistance_levels:
            neckline = levels.resistance_levels[0]
            depth = neckline - levels.swing_low
            return round(neckline + depth, 8), "双底测量目标 (DB MM)"

    elif pattern == "double top" and direction == "short":
        if levels.support_levels:
            neckline = levels.support_levels[-1]
            depth = levels.swing_high - neckline
            return round(neckline - depth, 8), "双顶测量目标 (DT MM)"

    elif pattern == "wedge":
        width = levels.swing_high - levels.swing_low
        if direction == "long":
            return round(price + width, 8), "楔形宽度投射 (Wedge MM)"
        else:
            return round(price - width, 8), "楔形宽度投射 (Wedge MM)"

    # Default: 2x risk from nearest S/R
    atr_est = (levels.swing_high - levels.swing_low) / 5
    if direction == "long":
        return round(price + 2 * atr_est, 8), "默认2倍风险目标"
    else:
        return round(price - 2 * atr_est, 8), "默认2倍风险目标"


def _infer_direction(patterns, structure, levels, df):
    """Infer trade direction from pattern + context."""
    price = df["close"].iloc[-1]

    if "double bottom" in patterns:
        return "long"
    if "double top" in patterns:
        return "short"
    if "wedge" in patterns:
        mid = (levels.ema_20 + levels.ema_50) / 2
        return "long" if price < mid else "short"

    if structure.cycle in ("breakout", "tight_channel"):
        closes = df["close"].values
        slope = closes[-1] - closes[-20] if len(closes) >= 20 else 0
        return "long" if slope > 0 else "short"

    if structure.htf_trend == "bullish":
        return "long"
    elif structure.htf_trend == "bearish":
        return "short"

    return None


def score_setup(patterns, structure, levels, df, context=None):
    """
    Score setup quality 0-1 based on:
    - Pattern clarity (detected patterns vs generic)
    - Context alignment (HTF trend agrees with direction)
    - Signal bar quality (last bar body size, close position)
    - Knowledge base match count
    """
    score = 0.0

    # 1. Pattern clarity (0-0.3)
    if patterns:
        pattern_score = min(len(patterns) * 0.15, 0.3)
        # Bonus for high-value patterns
        high_value = {"double bottom", "double top", "wedge", "head and shoulders"}
        if high_value & set(patterns):
            pattern_score = min(pattern_score + 0.1, 0.3)
        score += pattern_score
    # No patterns = 0 for this component

    # 2. HTF alignment (0-0.25)
    direction = _infer_direction(patterns, structure, levels, df)
    if direction and structure.htf_trend != "neutral":
        if (direction == "long" and structure.htf_trend == "bullish") or (
            direction == "short" and structure.htf_trend == "bearish"
        ):
            score += 0.25  # Full alignment
        else:
            score += 0.05  # Counter-trend, small credit for having a signal

    # 3. Signal bar quality (0-0.25)
    last_bar = df.iloc[-1]
    body = abs(last_bar["close"] - last_bar["open"])
    full_range = last_bar["high"] - last_bar["low"]
    if full_range > 0:
        body_ratio = body / full_range
        # Good signal bar: big body, small tails
        if body_ratio > 0.6:
            score += 0.25
        elif body_ratio > 0.4:
            score += 0.15
        else:
            score += 0.05

    # 4. Cycle position bonus (0-0.1)
    if structure.cycle_position == "early":
        score += 0.1
    elif structure.cycle_position == "middle":
        score += 0.05

    # 5. Knowledge base context (0-0.1)
    if context:
        rules_count = int(context.get("rule_quality_count", len(context.get("rules", []))))
        matches_count = len(context.get("matches", []))
        if rules_count >= 2 and matches_count >= 2:
            score += 0.1
        elif rules_count >= 1 or matches_count >= 1:
            score += 0.05

    # 6. Geometry confirmation bonus/penalty (-0.1 to +0.1)
    geom = context.get("geometry") if context else None
    if geom:
        g_score = float(geom.get("geometry_score", 0.0))
        if geom.get("confirmed"):
            score += min(0.1, g_score * 0.1)
        elif "wedge" in patterns:
            # If wedge keyword exists but geometry fails, penalize slightly.
            score -= 0.1

    return round(min(score, 1.0), 2)


def _apply_geometry_confirmation(patterns, geometry):
    """Use OHLC geometry as a gate for wedge-like keyword signals."""
    patterns = list(patterns or [])
    has_wedge_keyword = "wedge" in patterns
    wedge_confirmed = bool(geometry.get("confirmed")) and geometry.get("wedge_type") in (
        "rising_wedge",
        "falling_wedge",
    )

    if has_wedge_keyword and not wedge_confirmed:
        patterns = [p for p in patterns if p != "wedge"]
    elif not has_wedge_keyword and wedge_confirmed and geometry.get("geometry_score", 0) >= 0.7:
        patterns.append("wedge")

    return patterns


def calculate_risk(entry_price, stop_loss, account_size, risk_pct):
    """Position sizing based on stop distance and account risk %."""
    stop_distance = abs(entry_price - stop_loss)
    if stop_distance == 0:
        return RiskParams(
            risk_pct=risk_pct,
            position_size_usd=0,
            position_size_contracts=0,
            max_loss_usd=0,
        )

    max_loss = account_size * risk_pct
    position_size_usd = max_loss / (stop_distance / entry_price)
    position_size_contracts = position_size_usd / entry_price

    return RiskParams(
        risk_pct=risk_pct,
        position_size_usd=round(position_size_usd, 2),
        position_size_contracts=round(position_size_contracts, 4),
        max_loss_usd=round(max_loss, 2),
    )


def build_execution_plan(direction, patterns, structure, levels, df):
    """Build entry/stop/target based on structure, not mechanical ATR multiples."""
    price = df["close"].iloc[-1]
    atr = _calc_atr(df)

    # --- Entry type ---
    # Breakout/tight channel: stop order (let market confirm)
    # Trading range / broad channel: limit order (fade extremes)
    if structure.cycle in ("breakout", "tight_channel"):
        entry_type = "stop"
    elif structure.cycle == "trading_range":
        entry_type = "limit"
    else:
        entry_type = "stop"

    # --- Entry price ---
    if entry_type == "stop":
        if direction == "long":
            entry_price = df.iloc[-1]["high"]  # Buy stop above last bar high
        else:
            entry_price = df.iloc[-1]["low"]  # Sell stop below last bar low
    else:
        # Limit: enter at nearest S/R level
        if direction == "long" and levels.support_levels:
            entry_price = levels.support_levels[-1]  # Nearest support below
        elif direction == "short" and levels.resistance_levels:
            entry_price = levels.resistance_levels[0]  # Nearest resistance above
        else:
            entry_price = price

    # --- Stop loss (structure-based) ---
    stop_loss, stop_reason = _calc_stop_loss(direction, levels, df, atr)

    # Sanity check: stop must be on correct side of entry
    if direction == "long" and stop_loss >= entry_price:
        stop_loss = entry_price - atr * 1.0
        stop_reason = "ATR回退 (结构止损无效)"
    elif direction == "short" and stop_loss <= entry_price:
        stop_loss = entry_price + atr * 1.0
        stop_reason = "ATR回退 (结构止损无效)"

    # --- Targets ---
    pattern = patterns[0] if patterns else "default"
    target_2, target_reason = calculate_measured_move(pattern, levels, price, direction)

    # Target 1: scalp at ~1R
    risk = abs(entry_price - stop_loss)
    if direction == "long":
        target_1 = round(entry_price + risk, 8)
    else:
        target_1 = round(entry_price - risk, 8)

    # R:R ratios
    rr_1 = 1.0  # Scalp is always ~1R by definition
    rr_2 = round(abs(target_2 - entry_price) / risk, 2) if risk > 0 else 0

    return ExecutionPlan(
        direction=direction,
        entry_type=entry_type,
        entry_price=round(entry_price, 8),
        stop_loss=round(stop_loss, 8),
        target_1=round(target_1, 8),
        target_2=round(target_2, 8),
        risk_reward_1=rr_1,
        risk_reward_2=rr_2,
        stop_reason=stop_reason,
        target_reason=target_reason,
    )


def _calc_stop_loss(direction, levels, df, atr):
    """Calculate stop loss based on structure (S/R, swing levels), not flat ATR."""
    price = df["close"].iloc[-1]

    # Guard against zero/NaN ATR
    if atr <= 0 or pd.isna(atr):
        atr = (df["high"] - df["low"]).tail(14).mean()
        if atr <= 0 or pd.isna(atr):
            atr = price * 0.01  # Last resort: 1% of price

    if direction == "long":
        # Priority: nearest support > signal bar low > swing low > fallback ATR
        signal_bar_low = df.iloc[-1]["low"]
        candidates = []

        if levels.support_levels:
            below_supports = [s for s in levels.support_levels if s < price]
            if below_supports:
                nearest_sup = max(below_supports)
                candidates.append((nearest_sup, "最近支撑位下方"))
        candidates.append((signal_bar_low, "信号K线低点下方"))

        # Pick the tightest reasonable stop
        best = max(candidates, key=lambda x: x[0])
        stop = best[0] - atr * 0.1  # Small buffer below level
        return round(stop, 8), best[1]

    else:  # short
        signal_bar_high = df.iloc[-1]["high"]
        candidates = []

        if levels.resistance_levels:
            above_resists = [r for r in levels.resistance_levels if r > price]
            if above_resists:
                nearest_res = min(above_resists)
                candidates.append((nearest_res, "最近阻力位上方"))
        candidates.append((signal_bar_high, "信号K线高点上方"))

        # For short: stop must be ABOVE entry, pick the closest valid level.
        best = min(candidates, key=lambda x: x[0])
        stop = best[0] + atr * 0.1
        return round(stop, 8), best[1]


def build_invalidation(direction, structure, levels, df, patterns=None):
    """Define what makes the trade idea wrong."""
    atr = _calc_atr(df)

    # Price invalidation: beyond key structure level
    if direction == "long":
        if levels.support_levels:
            inv_price = min(levels.support_levels) - atr * 0.2
        else:
            inv_price = levels.swing_low - atr * 0.2
        price_dir = "below"
    else:
        if levels.resistance_levels:
            inv_price = max(levels.resistance_levels) + atr * 0.2
        else:
            inv_price = levels.swing_high + atr * 0.2
        price_dir = "above"

    # Structure invalidation
    patterns = set(patterns or [])
    if direction == "long":
        struct_cond = (
            "新低形成，W底失效"
            if "double bottom" in patterns
            else "趋势结构破坏，形成更低低点"
        )
    else:
        struct_cond = (
            "新高形成，双顶失效"
            if "double top" in patterns
            else "趋势结构破坏，形成更高高点"
        )

    # Time stop: TBTL rule (10 bars, 2 legs)
    time_stop = 48

    reason = f"价格{'跌破' if direction == 'long' else '突破'} {inv_price:.8f} 或 {struct_cond}"

    return Invalidation(
        price_level=round(inv_price, 8),
        price_direction=price_dir,
        structure_condition=struct_cond,
        time_stop_bars=time_stop,
        reason=reason,
    )


def _estimate_probability(patterns, structure, score):
    """Estimate win probability based on Brooks methodology."""
    base = 0.40

    # Pattern-based adjustments (Brooks probabilities)
    if "double bottom" in patterns:
        base = 0.60  # LL DB ~75%, discounted
    elif "double top" in patterns:
        base = 0.60
    elif "wedge" in patterns:
        base = 0.55

    # Cycle position adjustment
    if structure.cycle_position == "early":
        base += 0.05
    elif structure.cycle_position == "exhaustive":
        base -= 0.10  # Reversal zone, lower probability for trend trades

    # HTF alignment bonus
    if structure.htf_trend != "neutral":
        base += 0.05

    # Score-weighted adjustment
    base = base * (0.7 + 0.3 * score)

    return round(min(max(base, 0.15), 0.85), 2)


def generate_plan(
    symbol,
    timeframe,
    df,
    htf_df=None,
    context=None,
    account_size=ACCOUNT_SIZE,
    risk_pct=DEFAULT_RISK_PCT,
):
    """
    Orchestrate a complete trading plan from raw data + signal context.
    Returns a TradingPlan or None if the setup doesn't meet MIN_PLAN_SCORE.
    """
    if df is None or len(df) < 20:
        return None

    context = dict(context or {})
    raw_patterns = context.get("patterns", [])
    geometry = detect_wedge_geometry(df)
    patterns = _apply_geometry_confirmation(raw_patterns, geometry)
    context["patterns"] = patterns
    context["geometry"] = geometry

    # 1. Structure analysis
    structure = analyze_structure(df, htf_df)

    # 2. Key levels
    levels = find_key_levels(df)

    # 3. Score the setup (early filter)
    score = score_setup(patterns, structure, levels, df, context)
    if score < MIN_PLAN_SCORE:
        return None

    # 4. Infer direction
    direction = _infer_direction(patterns, structure, levels, df)
    if direction is None:
        return None

    # 5. Build execution plan (entry/stop/targets)
    execution = build_execution_plan(direction, patterns, structure, levels, df)

    # 6. Risk management
    risk = calculate_risk(
        execution.entry_price, execution.stop_loss, account_size, risk_pct
    )

    # 7. Invalidation conditions
    invalidation = build_invalidation(direction, structure, levels, df, patterns)

    # 8. Probability estimate
    probability = _estimate_probability(patterns, structure, score)

    # 9. Build analysis summary
    summary_parts = []
    summary_parts.append(f"周期: {structure.cycle} ({structure.cycle_position})")
    summary_parts.append(f"HTF: {structure.htf_trend}")
    if patterns:
        summary_parts.append(f"形态: {', '.join(patterns)}")
    if geometry.get("wedge_type"):
        summary_parts.append(
            f"几何: {geometry.get('wedge_type')} "
            f"(score={geometry.get('geometry_score', 0):.2f}, "
            f"breakout={'Y' if geometry.get('breakout_confirmed') else 'N'})"
        )
    summary_parts.append(f"方向: {direction} | R:R {execution.risk_reward_2}")
    analysis_summary = " | ".join(summary_parts)

    signal_ts = pd.Timestamp(df.index[-1]).to_pydatetime()
    if signal_ts.tzinfo is not None:
        signal_ts = signal_ts.replace(tzinfo=None)

    return TradingPlan(
        symbol=symbol,
        timeframe=timeframe,
        timestamp=signal_ts,
        structure=structure,
        levels=levels,
        execution=execution,
        risk=risk,
        invalidation=invalidation,
        score=score,
        probability=probability,
        visual_matches=context.get("matches", []) if context else [],
        knowledge_rules=context.get("rules", []) if context else [],
        geometry=geometry,
        analysis_summary=analysis_summary,
    )
