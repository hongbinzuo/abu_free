from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import time
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from trade_auditor.core import SimResult, simulate_trade


@dataclass(frozen=True)
class PriceActionConfig:
    tick_size: float = 0.25
    breakout_buffer_ticks: int = 1
    entry_offset_ticks: int = 1
    stop_offset_ticks: int = 1
    ema_period: int = 20
    volume_ma_period: int = 20
    support_window: int = 20
    min_breakout_body_ratio: float = 0.50
    min_close_percentile: float = 0.75
    max_ma_distance_ticks: float = 5.0
    max_sr_distance_ticks: float = 12.0
    min_pullback_bars: int = 3
    max_pullback_bars: int = 4
    second_leg_lookback: int = 12
    micro_channel_bars: int = 3
    min_volume_ratio: float = 1.0
    require_volume_expansion: bool = False
    no_trade_before: time = time(10, 10)
    no_trade_after: time = time(15, 55)
    session_timezone: str = "America/New_York"
    source_timezone: str | None = "UTC"
    target_r: float = 1.5
    time_stop_bars: int = 12
    fee_bps: float = 0.0
    slippage_bps: float = 0.0
    funding_bps_8h: float = 0.0
    allow_breakout_entries: bool = True
    allow_second_leg_entries: bool = True
    allow_micro_channel_entries: bool = True
    allow_overlapping_trades: bool = False
    max_same_direction_signals: int = 2


@dataclass(frozen=True)
class SignalRecord:
    timestamp: pd.Timestamp
    direction: str
    setup: str
    entry_price: float
    stop_price: float
    target_price: float
    risk_points: float
    risk_pct: float
    quality_score: float
    pullback_bars: int
    ma_distance_ticks: float
    sr_distance_ticks: float
    volume_ratio: float
    bar_range: float
    body_ratio: float
    close_position: float
    micro_channel_strength: float
    same_direction_count: int
    is_second_leg: bool
    is_micro_channel: bool
    notes: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["timestamp"] = pd.Timestamp(self.timestamp)
        return data


@dataclass(frozen=True)
class TradeRecord:
    signal_timestamp: pd.Timestamp
    entry_timestamp: pd.Timestamp | None
    exit_timestamp: pd.Timestamp | None
    direction: str
    setup: str
    result: str
    entry_price: float
    stop_price: float
    target_price: float
    exit_price: float | None
    risk_points: float
    risk_pct: float
    pnl_percent: float
    gross_pnl_percent: float
    costs_percent: float
    pnl_r: float
    duration_hours: float
    bars_held: int | None
    quality_score: float
    notes: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("signal_timestamp", "entry_timestamp", "exit_timestamp"):
            value = data[key]
            data[key] = pd.Timestamp(value) if value is not None else None
        return data


def _ensure_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    frame.columns = [str(col).lower() for col in frame.columns]
    required = {"open", "high", "low", "close"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")
    if "volume" not in frame.columns:
        frame["volume"] = 0.0
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        frame = frame.set_index("timestamp")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Input data must have a DatetimeIndex or a timestamp column.")
    frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        frame = frame[~frame.index.duplicated(keep="last")]
    return frame[["open", "high", "low", "close", "volume"]]


def _session_timestamp(ts: pd.Timestamp, config: PriceActionConfig) -> pd.Timestamp:
    stamp = pd.Timestamp(ts)
    session_tz = ZoneInfo(config.session_timezone)
    if stamp.tzinfo is None:
        if config.source_timezone:
            stamp = stamp.tz_localize(ZoneInfo(config.source_timezone))
        else:
            stamp = stamp.tz_localize(session_tz)
    return stamp.tz_convert(session_tz)


def _counter_streak(frame: pd.DataFrame, idx: int, direction: str) -> int:
    if idx <= 0:
        return 0
    streak = 0
    for j in range(idx - 1, -1, -1):
        open_price = float(frame.iloc[j]["open"])
        close_price = float(frame.iloc[j]["close"])
        if direction == "long":
            is_counter = close_price < open_price
        else:
            is_counter = close_price > open_price
        if not is_counter:
            break
        streak += 1
    return streak


def _micro_channel_strength(frame: pd.DataFrame, idx: int, direction: str, bars: int) -> float:
    if idx - bars < 0:
        return 0.0
    window = frame.iloc[idx - bars : idx]
    if len(window) < bars:
        return 0.0

    monotonic = False
    close_score = 0.0
    doji_penalty = 0.0

    if direction == "long":
        monotonic = window["low"].diff().dropna().gt(0).all()
        close_score = (window["close"] >= window["open"]).mean()
    else:
        monotonic = window["high"].diff().dropna().lt(0).all()
        close_score = (window["close"] <= window["open"]).mean()

    ranges = (window["high"] - window["low"]).clip(lower=1e-9)
    bodies = (window["close"] - window["open"]).abs()
    body_ratio = (bodies / ranges).mean()
    doji_penalty = (body_ratio < 0.25) * 0.25

    if not monotonic:
        return 0.0
    score = 0.50 + 0.30 * close_score + 0.20 * min(body_ratio, 1.0) - doji_penalty
    return round(max(score, 0.0), 4)


def prepare_features(df: pd.DataFrame, config: PriceActionConfig | None = None) -> pd.DataFrame:
    config = config or PriceActionConfig()
    frame = _ensure_ohlcv(df)

    ranges = (frame["high"] - frame["low"]).clip(lower=1e-9)
    frame["bar_range"] = ranges
    frame["body_size"] = (frame["close"] - frame["open"]).abs()
    frame["body_ratio"] = frame["body_size"] / ranges
    frame["close_position"] = (frame["close"] - frame["low"]) / ranges
    frame["ema"] = frame["close"].ewm(span=config.ema_period, adjust=False).mean()
    frame["volume_ma"] = (
        frame["volume"].rolling(config.volume_ma_period, min_periods=1).mean().shift(1)
    )
    frame["volume_ratio"] = frame["volume"] / frame["volume_ma"].replace(0, pd.NA)
    frame["volume_ratio"] = frame["volume_ratio"].fillna(1.0)
    frame["prev_high"] = frame["high"].shift(1)
    frame["prev_low"] = frame["low"].shift(1)
    frame["rolling_support"] = frame["low"].shift(1).rolling(config.support_window).min()
    frame["rolling_resistance"] = frame["high"].shift(1).rolling(config.support_window).max()
    frame["breakout_up"] = (
        frame["high"] >= frame["prev_high"] + config.tick_size * config.breakout_buffer_ticks
    )
    frame["breakout_down"] = (
        frame["low"] <= frame["prev_low"] - config.tick_size * config.breakout_buffer_ticks
    )
    frame["bull_close_position"] = frame["close_position"]
    frame["bear_close_position"] = 1.0 - frame["close_position"]
    frame["strong_breakout_up"] = (
        frame["breakout_up"]
        & (frame["close"] > frame["open"])
        & (frame["body_ratio"] >= config.min_breakout_body_ratio)
        & (frame["bull_close_position"] >= config.min_close_percentile)
    )
    frame["strong_breakout_down"] = (
        frame["breakout_down"]
        & (frame["close"] < frame["open"])
        & (frame["body_ratio"] >= config.min_breakout_body_ratio)
        & (frame["bear_close_position"] >= config.min_close_percentile)
    )
    frame["ma_distance_ticks_long"] = (
        (frame["close"] - frame["ema"]).abs() / config.tick_size
    )
    frame["sr_distance_ticks_long"] = (
        (frame["close"] - frame["rolling_support"]).abs() / config.tick_size
    )
    frame["sr_distance_ticks_short"] = (
        (frame["rolling_resistance"] - frame["close"]).abs() / config.tick_size
    )

    pullbacks_long = []
    pullbacks_short = []
    second_leg_long = []
    second_leg_short = []
    same_dir_long = []
    same_dir_short = []
    micro_long = []
    micro_short = []

    for idx in range(len(frame)):
        long_pullback = _counter_streak(frame, idx, "long")
        short_pullback = _counter_streak(frame, idx, "short")
        pullbacks_long.append(long_pullback)
        pullbacks_short.append(short_pullback)
        micro_long.append(
            _micro_channel_strength(frame, idx, "long", config.micro_channel_bars)
        )
        micro_short.append(
            _micro_channel_strength(frame, idx, "short", config.micro_channel_bars)
        )

        left = max(0, idx - config.second_leg_lookback)
        recent = frame.iloc[left:idx]
        same_dir_long.append(int(recent["strong_breakout_up"].sum()))
        same_dir_short.append(int(recent["strong_breakout_down"].sum()))

        prior_long = recent.index[recent["strong_breakout_up"]].tolist()
        prior_short = recent.index[recent["strong_breakout_down"]].tolist()

        long_second = False
        if prior_long and config.min_pullback_bars <= long_pullback <= config.max_pullback_bars:
            last_prior = frame.index.get_loc(prior_long[-1])
            pullback_slice = frame.iloc[idx - long_pullback : idx]
            pullback_low = float(pullback_slice["low"].min()) if not pullback_slice.empty else None
            leg1_low = float(frame.iloc[last_prior]["low"])
            long_second = pullback_low is not None and pullback_low > leg1_low

        short_second = False
        if prior_short and config.min_pullback_bars <= short_pullback <= config.max_pullback_bars:
            last_prior = frame.index.get_loc(prior_short[-1])
            pullback_slice = frame.iloc[idx - short_pullback : idx]
            pullback_high = (
                float(pullback_slice["high"].max()) if not pullback_slice.empty else None
            )
            leg1_high = float(frame.iloc[last_prior]["high"])
            short_second = pullback_high is not None and pullback_high < leg1_high

        second_leg_long.append(long_second)
        second_leg_short.append(short_second)

    frame["pullback_bars_long"] = pullbacks_long
    frame["pullback_bars_short"] = pullbacks_short
    frame["second_leg_long"] = second_leg_long
    frame["second_leg_short"] = second_leg_short
    frame["same_dir_long_count"] = same_dir_long
    frame["same_dir_short_count"] = same_dir_short
    frame["micro_channel_long_strength"] = micro_long
    frame["micro_channel_short_strength"] = micro_short

    return frame


def _quality_score(
    *,
    breakout_strength: float,
    near_ma: bool,
    near_sr: bool,
    pullback_ok: bool,
    volume_ok: bool,
    second_leg: bool,
    micro_channel: bool,
) -> float:
    score = 0.35 * breakout_strength
    score += 0.15 if near_ma else 0.0
    score += 0.15 if near_sr else 0.0
    score += 0.10 if pullback_ok else 0.0
    score += 0.10 if volume_ok else 0.0
    score += 0.10 if second_leg else 0.0
    score += 0.05 if micro_channel else 0.0
    return round(min(score, 1.0), 4)


def _in_session(ts: pd.Timestamp, config: PriceActionConfig) -> bool:
    local = _session_timestamp(ts, config)
    session_clock = local.timetz().replace(tzinfo=None)
    return config.no_trade_before <= session_clock <= config.no_trade_after


def _build_signal(
    frame: pd.DataFrame,
    idx: int,
    direction: str,
    setup: str,
    quality_score: float,
    notes: list[str],
    config: PriceActionConfig,
) -> SignalRecord:
    bar = frame.iloc[idx]
    ts = pd.Timestamp(frame.index[idx])

    if direction == "long":
        entry_price = float(bar["high"] + config.tick_size * config.entry_offset_ticks)
        stop_anchor = float(bar["low"])
        risk_points = entry_price - (stop_anchor - config.tick_size * config.stop_offset_ticks)
        stop_price = entry_price - risk_points
        target_price = entry_price + risk_points * config.target_r
        pullback_bars = int(bar["pullback_bars_long"])
        ma_distance_ticks = float(bar["ma_distance_ticks_long"])
        sr_distance_ticks = float(bar["sr_distance_ticks_long"])
        close_position = float(bar["bull_close_position"])
        micro_strength = float(bar["micro_channel_long_strength"])
        same_direction_count = int(bar["same_dir_long_count"])
        is_second_leg = bool(bar["second_leg_long"])
        is_micro_channel = micro_strength > 0.0
    else:
        entry_price = float(bar["low"] - config.tick_size * config.entry_offset_ticks)
        stop_anchor = float(bar["high"])
        risk_points = (stop_anchor + config.tick_size * config.stop_offset_ticks) - entry_price
        stop_price = entry_price + risk_points
        target_price = entry_price - risk_points * config.target_r
        pullback_bars = int(bar["pullback_bars_short"])
        ma_distance_ticks = float(bar["ma_distance_ticks_long"])
        sr_distance_ticks = float(bar["sr_distance_ticks_short"])
        close_position = float(bar["bear_close_position"])
        micro_strength = float(bar["micro_channel_short_strength"])
        same_direction_count = int(bar["same_dir_short_count"])
        is_second_leg = bool(bar["second_leg_short"])
        is_micro_channel = micro_strength > 0.0

    risk_pct = risk_points / max(entry_price, 1e-9) * 100.0

    return SignalRecord(
        timestamp=ts,
        direction=direction,
        setup=setup,
        entry_price=round(entry_price, 6),
        stop_price=round(stop_price, 6),
        target_price=round(target_price, 6),
        risk_points=round(risk_points, 6),
        risk_pct=round(risk_pct, 6),
        quality_score=quality_score,
        pullback_bars=pullback_bars,
        ma_distance_ticks=round(ma_distance_ticks, 4),
        sr_distance_ticks=round(sr_distance_ticks, 4),
        volume_ratio=round(float(bar["volume_ratio"]), 4),
        bar_range=round(float(bar["bar_range"]), 6),
        body_ratio=round(float(bar["body_ratio"]), 4),
        close_position=round(close_position, 4),
        micro_channel_strength=round(micro_strength, 4),
        same_direction_count=same_direction_count,
        is_second_leg=is_second_leg,
        is_micro_channel=is_micro_channel,
        notes="; ".join(notes),
    )


def generate_signals(
    df: pd.DataFrame, config: PriceActionConfig | None = None
) -> pd.DataFrame:
    config = config or PriceActionConfig()
    frame = prepare_features(df, config)
    signals: list[SignalRecord] = []

    for idx in range(1, len(frame)):
        ts = pd.Timestamp(frame.index[idx])
        if not _in_session(ts, config):
            continue

        bar = frame.iloc[idx]
        for direction in ("long", "short"):
            is_breakout = bool(
                bar["strong_breakout_up"] if direction == "long" else bar["strong_breakout_down"]
            )
            if not is_breakout:
                continue

            near_ma = float(bar["ma_distance_ticks_long"]) <= config.max_ma_distance_ticks
            sr_distance = (
                float(bar["sr_distance_ticks_long"])
                if direction == "long"
                else float(bar["sr_distance_ticks_short"])
            )
            near_sr = sr_distance <= config.max_sr_distance_ticks
            volume_ok = float(bar["volume_ratio"]) >= config.min_volume_ratio
            if config.require_volume_expansion and not volume_ok:
                continue

            pullback_bars = int(
                bar["pullback_bars_long"] if direction == "long" else bar["pullback_bars_short"]
            )
            pullback_ok = pullback_bars >= config.min_pullback_bars
            is_second_leg = bool(
                bar["second_leg_long"] if direction == "long" else bar["second_leg_short"]
            )
            micro_strength = float(
                bar["micro_channel_long_strength"]
                if direction == "long"
                else bar["micro_channel_short_strength"]
            )
            same_direction_count = int(
                bar["same_dir_long_count"] if direction == "long" else bar["same_dir_short_count"]
            )

            if same_direction_count >= config.max_same_direction_signals:
                continue

            breakout_strength = float(bar["body_ratio"])
            quality = _quality_score(
                breakout_strength=breakout_strength,
                near_ma=near_ma,
                near_sr=near_sr,
                pullback_ok=pullback_ok,
                volume_ok=volume_ok,
                second_leg=is_second_leg,
                micro_channel=micro_strength > 0.0,
            )
            notes = []
            if near_ma:
                notes.append("near_ema")
            if near_sr:
                notes.append("near_sr")
            if pullback_ok:
                notes.append(f"pullback={pullback_bars}")
            if volume_ok:
                notes.append(f"volume_ratio={float(bar['volume_ratio']):.2f}")
            if is_second_leg:
                notes.append("second_leg")
            if micro_strength > 0.0:
                notes.append(f"micro_channel={micro_strength:.2f}")

            setup = ""
            if (
                is_second_leg
                and config.allow_second_leg_entries
                and config.min_pullback_bars <= pullback_bars <= config.max_pullback_bars
            ):
                setup = "second_leg"
            elif micro_strength > 0.0 and config.allow_micro_channel_entries:
                setup = "micro_channel"
            elif config.allow_breakout_entries and pullback_ok:
                setup = "breakout"
            else:
                continue

            signals.append(
                _build_signal(frame, idx, direction, setup, quality, notes, config)
            )

    if not signals:
        return pd.DataFrame(
            columns=[field for field in SignalRecord.__dataclass_fields__.keys()]
        )
    signal_df = pd.DataFrame([signal.to_dict() for signal in signals]).sort_values(
        "timestamp"
    )
    return signal_df.reset_index(drop=True)


def _trade_from_signal(
    frame: pd.DataFrame,
    signal: SignalRecord,
    sim: SimResult,
) -> TradeRecord:
    candles = frame.loc[signal.timestamp :]
    entry_ts = (
        pd.Timestamp(candles.index[sim.entry_bar_idx])
        if sim.entry_bar_idx is not None and sim.entry_bar_idx < len(candles)
        else None
    )
    exit_ts = (
        pd.Timestamp(candles.index[sim.exit_bar_idx])
        if sim.exit_bar_idx is not None and sim.exit_bar_idx < len(candles)
        else None
    )
    if signal.direction == "long":
        gross_points = (
            float(sim.exit_price) - signal.entry_price if sim.exit_price is not None else 0.0
        )
    else:
        gross_points = (
            signal.entry_price - float(sim.exit_price) if sim.exit_price is not None else 0.0
        )

    cost_points = signal.entry_price * (float(sim.costs_percent) / 100.0)
    pnl_r = (gross_points - cost_points) / max(signal.risk_points, 1e-9)
    bars_held = (
        sim.exit_bar_idx - sim.entry_bar_idx + 1
        if sim.entry_bar_idx is not None and sim.exit_bar_idx is not None
        else None
    )

    return TradeRecord(
        signal_timestamp=signal.timestamp,
        entry_timestamp=entry_ts,
        exit_timestamp=exit_ts,
        direction=signal.direction,
        setup=signal.setup,
        result=sim.result,
        entry_price=signal.entry_price,
        stop_price=signal.stop_price,
        target_price=signal.target_price,
        exit_price=float(sim.exit_price) if sim.exit_price is not None else None,
        risk_points=signal.risk_points,
        risk_pct=signal.risk_pct,
        pnl_percent=float(sim.pnl_percent),
        gross_pnl_percent=float(sim.gross_pnl_percent),
        costs_percent=float(sim.costs_percent),
        pnl_r=round(pnl_r, 4),
        duration_hours=float(sim.duration_hours),
        bars_held=bars_held,
        quality_score=signal.quality_score,
        notes=signal.notes,
    )


def backtest_signals(
    df: pd.DataFrame,
    signals_df: pd.DataFrame,
    config: PriceActionConfig | None = None,
) -> pd.DataFrame:
    config = config or PriceActionConfig()
    frame = _ensure_ohlcv(df)
    if signals_df.empty:
        return pd.DataFrame(columns=[field for field in TradeRecord.__dataclass_fields__.keys()])

    trades: list[TradeRecord] = []
    blocked_until: pd.Timestamp | None = None

    for row in signals_df.itertuples(index=False):
        signal = SignalRecord(
            timestamp=pd.Timestamp(row.timestamp),
            direction=row.direction,
            setup=row.setup,
            entry_price=float(row.entry_price),
            stop_price=float(row.stop_price),
            target_price=float(row.target_price),
            risk_points=float(row.risk_points),
            risk_pct=float(row.risk_pct),
            quality_score=float(row.quality_score),
            pullback_bars=int(row.pullback_bars),
            ma_distance_ticks=float(row.ma_distance_ticks),
            sr_distance_ticks=float(row.sr_distance_ticks),
            volume_ratio=float(row.volume_ratio),
            bar_range=float(row.bar_range),
            body_ratio=float(row.body_ratio),
            close_position=float(row.close_position),
            micro_channel_strength=float(row.micro_channel_strength),
            same_direction_count=int(row.same_direction_count),
            is_second_leg=bool(row.is_second_leg),
            is_micro_channel=bool(row.is_micro_channel),
            notes=str(row.notes),
        )
        if (
            not config.allow_overlapping_trades
            and blocked_until is not None
            and signal.timestamp <= blocked_until
        ):
            continue

        candles = frame.loc[signal.timestamp :]
        if candles.empty:
            continue

        sim = simulate_trade(
            direction=signal.direction,
            entry_type="stop",
            entry_price=signal.entry_price,
            stop_loss=signal.stop_price,
            target_1=signal.target_price,
            target_2=signal.target_price,
            candles_df=candles,
            invalidation_price=None,
            time_stop_bars=config.time_stop_bars,
            fee_bps=config.fee_bps,
            slippage_bps=config.slippage_bps,
            funding_bps_8h=config.funding_bps_8h,
        )
        if sim.result in {"NOT_ENTERED", "ACTIVE", "INVALID"}:
            continue

        trade = _trade_from_signal(frame, signal, sim)
        trades.append(trade)
        if not config.allow_overlapping_trades and trade.exit_timestamp is not None:
            blocked_until = trade.exit_timestamp

    if not trades:
        return pd.DataFrame(columns=[field for field in TradeRecord.__dataclass_fields__.keys()])
    return pd.DataFrame([trade.to_dict() for trade in trades]).sort_values(
        "signal_timestamp"
    ).reset_index(drop=True)


def summarize_trades(trades_df: pd.DataFrame) -> dict[str, Any]:
    if trades_df.empty:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "time_stops": 0,
            "win_rate": 0.0,
            "avg_pnl_percent": 0.0,
            "avg_pnl_r": 0.0,
            "total_pnl_percent": 0.0,
            "total_pnl_r": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
            "avg_quality_score": 0.0,
        }

    resolved = trades_df.copy()
    wins = resolved[resolved["pnl_r"] > 0]
    losses = resolved[resolved["pnl_r"] < 0]
    gross_win = float(wins["pnl_r"].sum())
    gross_loss = abs(float(losses["pnl_r"].sum()))
    if gross_loss > 0:
        profit_factor = gross_win / gross_loss
    elif gross_win > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    cumulative = resolved["pnl_r"].cumsum()
    peak = cumulative.cummax()
    drawdown = peak - cumulative

    return {
        "trades": int(len(resolved)),
        "wins": int((resolved["pnl_r"] > 0).sum()),
        "losses": int((resolved["pnl_r"] < 0).sum()),
        "time_stops": int((resolved["result"] == "TIME_STOP").sum()),
        "win_rate": round(float((resolved["pnl_r"] > 0).mean()), 4),
        "avg_pnl_percent": round(float(resolved["pnl_percent"].mean()), 4),
        "avg_pnl_r": round(float(resolved["pnl_r"].mean()), 4),
        "total_pnl_percent": round(float(resolved["pnl_percent"].sum()), 4),
        "total_pnl_r": round(float(resolved["pnl_r"].sum()), 4),
        "profit_factor": round(float(profit_factor), 4),
        "max_drawdown_r": round(float(drawdown.max()), 4),
        "avg_quality_score": round(float(resolved["quality_score"].mean()), 4),
    }


def summarize_by_setup(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df.empty:
        return pd.DataFrame(
            columns=["setup", "trades", "win_rate", "avg_pnl_r", "total_pnl_r"]
        )
    grouped = (
        trades_df.groupby("setup")
        .agg(
            trades=("setup", "size"),
            win_rate=("pnl_r", lambda s: float((s > 0).mean())),
            avg_pnl_r=("pnl_r", "mean"),
            total_pnl_r=("pnl_r", "sum"),
        )
        .reset_index()
        .sort_values(["total_pnl_r", "win_rate"], ascending=False)
    )
    return grouped.round(4)


def summarize_by_hour(trades_df: pd.DataFrame, config: PriceActionConfig | None = None) -> pd.DataFrame:
    if trades_df.empty:
        return pd.DataFrame(columns=["hour_et", "trades", "win_rate", "avg_pnl_r"])
    config = config or PriceActionConfig()
    session_hours = pd.to_datetime(trades_df["signal_timestamp"]).map(
        lambda ts: _session_timestamp(pd.Timestamp(ts), config).hour
    )
    grouped = (
        trades_df.assign(hour_et=session_hours)
        .groupby("hour_et")
        .agg(
            trades=("hour_et", "size"),
            win_rate=("pnl_r", lambda s: float((s > 0).mean())),
            avg_pnl_r=("pnl_r", "mean"),
        )
        .reset_index()
        .sort_values("hour_et")
    )
    return grouped.round(4)
