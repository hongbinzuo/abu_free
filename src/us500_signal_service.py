from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class DeliveryConfig:
    lookback_minutes: int = 65
    max_signals_per_run: int = 3


def load_json_state(path: str | Path) -> dict[str, Any]:
    state_path = Path(path)
    if not state_path.exists():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_json_state(path: str | Path, payload: dict[str, Any]) -> None:
    state_path = Path(path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def signal_key(row: dict[str, Any]) -> str:
    ts = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"{ts}|{row.get('direction','')}|{row.get('setup','')}|"
        f"{float(row.get('entry_price', 0.0)):.4f}"
    )


def select_recent_unposted_signals(
    signals_df: pd.DataFrame,
    state: dict[str, Any],
    config: DeliveryConfig | None = None,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    config = config or DeliveryConfig()
    if signals_df is None or signals_df.empty:
        return pd.DataFrame(columns=list(signals_df.columns) if signals_df is not None else [])

    now = (now_utc or datetime.now(UTC)).replace(tzinfo=None)
    cutoff = now - timedelta(minutes=config.lookback_minutes)
    posted = set(state.get("posted_signal_keys", []))

    frame = signals_df.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame[frame["timestamp"] >= cutoff].sort_values("timestamp")
    if frame.empty:
        return frame

    mask = []
    for row in frame.to_dict(orient="records"):
        mask.append(signal_key(row) not in posted)
    frame = frame.loc[mask]
    if frame.empty:
        return frame

    if config.max_signals_per_run > 0:
        frame = frame.tail(config.max_signals_per_run)
    return frame.reset_index(drop=True)


def _fmt(value: float, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


def build_discord_message(
    signals_df: pd.DataFrame,
    *,
    mention: str = "",
    market_label: str = "US500",
) -> str:
    lines: list[str] = []
    if mention:
        lines.append(mention)
    lines.append(f"**{market_label} Hourly Signals**")
    for row in signals_df.to_dict(orient="records"):
        ts = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M UTC")
        lines.append(
            f"- `{ts}` `{row['direction']}` `{row['setup']}` "
            f"entry `{_fmt(row['entry_price'])}` stop `{_fmt(row['stop_price'])}` "
            f"target `{_fmt(row['target_price'])}` score `{float(row['quality_score']):.2f}`"
        )
        extras = (
            f"pullback `{int(row['pullback_bars'])}` "
            f"vol `{float(row['volume_ratio']):.2f}` "
            f"ma_dist `{float(row['ma_distance_ticks']):.1f}t` "
            f"sr_dist `{float(row['sr_distance_ticks']):.1f}t`"
        )
        lines.append(f"  {extras}")

    content = "\n".join(lines)
    if len(content) > 1990:
        content = content[:1987] + "..."
    return content


def build_markdown_report(
    candles_count: int,
    signals_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    generated_at: datetime,
    state_path: str | Path,
) -> str:
    lines = []
    lines.append("# US500 Hourly Signal Report")
    lines.append("")
    lines.append(f"- Generated at: `{generated_at.strftime('%Y-%m-%d %H:%M:%S UTC')}`")
    lines.append(f"- Candles loaded: `{candles_count}`")
    lines.append(f"- Total signals found: `{len(signals_df)}`")
    lines.append(f"- New signals this run: `{len(recent_df)}`")
    lines.append(f"- State file: `{Path(state_path)}`")
    lines.append("")
    lines.append("## New Signals")
    lines.append("")
    if recent_df.empty:
        lines.append("- None")
    else:
        for row in recent_df.to_dict(orient="records"):
            ts = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
            lines.append(
                f"- `{ts}` `{row['direction']}` `{row['setup']}` "
                f"entry `{_fmt(row['entry_price'])}` stop `{_fmt(row['stop_price'])}` "
                f"target `{_fmt(row['target_price'])}` score `{float(row['quality_score']):.2f}`"
            )
    lines.append("")
    return "\n".join(lines).strip() + "\n"
