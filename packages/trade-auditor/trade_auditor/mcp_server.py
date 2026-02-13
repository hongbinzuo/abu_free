"""
trade_auditor MCP Server — exposes signal audit tools for AI agents.
"""

import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

import ccxt
import duckdb
import pandas as pd
from mcp.server.fastmcp import FastMCP

# Add abu_free/src to path so we can import config and db_manager.
# The MCP server is expected to run with cwd = abu_free project root.
_project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(_project_root / "src"))

from config import DUCKDB_PATH
from db_manager import DBManager

from trade_auditor.core import SimResult, simulate_trade

# --- Shared instances ---

TIMEFRAME = "1h"
EXCHANGE_MAX_RETRIES = 3
EXCHANGE_BACKOFF_SECONDS = 1.5

db = DBManager(DUCKDB_PATH)
exchange = ccxt.gateio(
    {
        "enableRateLimit": True,
        "timeout": 30000,
        "options": {"defaultType": "swap"},
    }
)
_markets_loaded = False

mcp = FastMCP("trade-auditor")


# --- Helpers ---


def _ensure_markets():
    global _markets_loaded
    if not _markets_loaded:
        exchange.load_markets()
        _markets_loaded = True


def _parse_price(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def _fmt_price(value):
    s = f"{value:.10f}"
    return s.rstrip("0").rstrip(".")


def _call_exchange_with_retry(label, fn, *args, retries=EXCHANGE_MAX_RETRIES, **kwargs):
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            return fn(*args, **kwargs)
        except (ccxt.NetworkError, ccxt.ExchangeNotAvailable) as e:
            last_error = e
            wait_s = EXCHANGE_BACKOFF_SECONDS * (2 ** (attempt - 1))
            time.sleep(wait_s)
        except ccxt.ExchangeError:
            raise
    raise last_error


def _fetch_candles_since(symbol, timeframe, since_dt):
    """Fetch candles with DB cache."""
    cached = db.get_candles_since(symbol, timeframe, since_dt)
    latest_ts = db.get_latest_candle_ts(symbol, timeframe)

    if latest_ts is not None:
        fetch_since_ms = int(latest_ts.timestamp() * 1000) + 1
    else:
        fetch_since_ms = int(since_dt.timestamp() * 1000)

    now_ms = int(datetime.now().timestamp() * 1000)
    new_ohlcv = []
    batch_size = 500

    while fetch_since_ms < now_ms:
        ohlcv = _call_exchange_with_retry(
            f"fetch_ohlcv {symbol}",
            exchange.fetch_ohlcv,
            symbol,
            timeframe,
            since=fetch_since_ms,
            limit=batch_size,
        )
        if not ohlcv:
            break
        new_ohlcv.extend(ohlcv)
        last_ts = ohlcv[-1][0]
        if last_ts <= fetch_since_ms:
            break
        fetch_since_ms = last_ts + 1
        time.sleep(0.1)

    if new_ohlcv:
        new_df = pd.DataFrame(
            new_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms")
        new_df.set_index("timestamp", inplace=True)
        new_df = new_df[~new_df.index.duplicated(keep="last")]
        db.save_candles(symbol, timeframe, new_df)

        if not cached.empty:
            combined = pd.concat([cached, new_df])
            combined = combined[~combined.index.duplicated(keep="last")]
            return combined.sort_index()
        return new_df.sort_index()

    return cached


def _evaluate_plan(row):
    """Evaluate a single plan row, return dict with result info."""
    plan_id = int(row["id"])
    symbol = row["symbol"]
    direction = row["direction"]

    entry_price = _parse_price(row["entry_price"])
    stop_loss = _parse_price(row["stop_loss"])
    target_1 = _parse_price(row["target_price"])
    target_2 = _parse_price(row["target_2"])
    invalidation_price = row.get("invalidation_price")
    try:
        if invalidation_price is None or pd.isna(invalidation_price):
            invalidation_price = None
    except (TypeError, ValueError):
        invalidation_price = None
    time_stop_bars = row.get("time_stop_bars")
    try:
        if time_stop_bars is None or pd.isna(time_stop_bars):
            time_stop_bars = 10
        else:
            time_stop_bars = int(time_stop_bars)
    except (TypeError, ValueError):
        time_stop_bars = 10
    entry_type = row.get("entry_type")
    try:
        if entry_type is None or pd.isna(entry_type):
            entry_type = "stop"
    except (TypeError, ValueError):
        entry_type = "stop"
    created_at = pd.Timestamp(row["created_at"]).to_pydatetime()

    if any(v is None for v in [entry_price, stop_loss, target_1]):
        return {"plan_id": plan_id, "symbol": symbol, "error": "missing price data"}
    if target_2 is None:
        target_2 = target_1

    _ensure_markets()
    if symbol not in exchange.markets:
        return {
            "plan_id": plan_id,
            "symbol": symbol,
            "error": f"{symbol} not on exchange",
        }

    try:
        candles = _fetch_candles_since(symbol, TIMEFRAME, created_at)
    except Exception as e:
        return {"plan_id": plan_id, "symbol": symbol, "error": str(e)}

    if candles.empty or len(candles) < 2:
        return {
            "plan_id": plan_id,
            "symbol": symbol,
            "direction": direction,
            "result": "ACTIVE",
            "pnl_percent": 0.0,
            "duration_hours": 0.0,
        }

    sim = simulate_trade(
        direction=direction,
        entry_type=entry_type,
        entry_price=entry_price,
        stop_loss=stop_loss,
        target_1=target_1,
        target_2=target_2,
        candles_df=candles,
        invalidation_price=invalidation_price,
        time_stop_bars=time_stop_bars,
    )

    # Save to DB
    db.save_plan_result(plan_id, sim.result, sim.pnl_percent, sim.duration_hours)
    if sim.result != "ACTIVE":
        db.update_plan_status(plan_id, sim.result)

    return {
        "plan_id": plan_id,
        "symbol": symbol,
        "direction": direction,
        "result": sim.result,
        "pnl_percent": sim.pnl_percent,
        "duration_hours": sim.duration_hours,
        "exit_price": _fmt_price(sim.exit_price) if sim.exit_price else None,
    }


def _format_summary(results):
    """Format results list into a summary string."""
    total = len(results)
    errors = [r for r in results if "error" in r]
    evaluated = [r for r in results if "error" not in r]
    by_result = Counter(r["result"] for r in evaluated)
    resolved = [r for r in evaluated if r["result"] not in ("NOT_ENTERED", "ACTIVE")]
    wins = [r for r in resolved if r["result"] in ("TARGET_1", "TARGET_2")]
    losses = [r for r in resolved if r["result"] == "STOP_LOSS"]

    lines = []
    lines.append(f"Total: {total} plans ({len(errors)} errors)")
    for label in [
        "NOT_ENTERED",
        "ACTIVE",
        "STOP_LOSS",
        "TARGET_1",
        "TARGET_2",
        "TIME_STOP",
    ]:
        if by_result.get(label, 0) > 0:
            lines.append(f"  {label}: {by_result[label]}")

    if resolved:
        win_rate = len(wins) / len(resolved) * 100
        avg_pnl = mean(r["pnl_percent"] for r in resolved)
        avg_win = mean(r["pnl_percent"] for r in wins) if wins else 0
        avg_loss = mean(r["pnl_percent"] for r in losses) if losses else 0
        lines.append(f"Win rate: {win_rate:.1f}% ({len(wins)}/{len(resolved)})")
        lines.append(
            f"Avg PnL: {avg_pnl:+.2f}% | Avg win: {avg_win:+.2f}% | Avg loss: {avg_loss:+.2f}%"
        )

    lines.append("")
    lines.append("Detail:")
    for r in evaluated:
        pnl = r.get("pnl_percent", 0)
        dur = r.get("duration_hours", 0)
        lines.append(
            f"  #{r['plan_id']} {r['symbol']} {r.get('direction', '')} -> {r['result']} PnL:{pnl:+.2f}% {dur:.1f}h"
        )
    for r in errors:
        lines.append(f"  #{r['plan_id']} {r['symbol']} -> ERROR: {r['error']}")

    return "\n".join(lines)


# --- MCP Tools ---


@mcp.tool()
def audit_all_pending() -> str:
    """Audit all pending trading plans. Fetches candles, simulates trades, saves results."""
    plans_df = db.get_pending_plans()
    if plans_df.empty:
        return "No pending plans found."

    evaluated_ids = db.get_evaluated_plan_ids()
    if evaluated_ids:
        plans_df = plans_df[~plans_df["id"].isin(evaluated_ids)]
    if plans_df.empty:
        return "All plans already evaluated."

    results = []
    for idx in range(len(plans_df)):
        row = plans_df.iloc[idx]
        result = _evaluate_plan(row)
        results.append(result)

    return _format_summary(results)


@mcp.tool()
def audit_symbol(symbol: str) -> str:
    """Audit all pending plans for a specific symbol (e.g. 'BTC/USDT:USDT')."""
    plans_df = db.get_pending_plans()
    if plans_df.empty:
        return "No pending plans found."

    plans_df = plans_df[plans_df["symbol"] == symbol]
    if plans_df.empty:
        return f"No pending plans for {symbol}."

    results = []
    for idx in range(len(plans_df)):
        row = plans_df.iloc[idx]
        result = _evaluate_plan(row)
        results.append(result)

    return _format_summary(results)


@mcp.tool()
def get_audit_summary() -> str:
    """Get summary statistics of all audit results from the database."""
    df = db.conn.execute("""
        SELECT pr.result, pr.pnl_percent, pr.duration_hours,
               tp.symbol, tp.direction
        FROM plan_results pr
        JOIN trading_plans tp ON pr.plan_id = tp.id
        ORDER BY pr.evaluated_at DESC
    """).fetchdf()

    if df.empty:
        return "No audit results in database yet."

    total = len(df)
    by_result = Counter(df["result"])
    resolved = df[~df["result"].isin(["NOT_ENTERED", "ACTIVE"])]
    wins = resolved[resolved["result"].isin(["TARGET_1", "TARGET_2"])]
    losses = resolved[resolved["result"] == "STOP_LOSS"]

    lines = []
    lines.append(f"Total audited: {total}")
    for label in [
        "NOT_ENTERED",
        "ACTIVE",
        "STOP_LOSS",
        "TARGET_1",
        "TARGET_2",
        "TIME_STOP",
    ]:
        if by_result.get(label, 0) > 0:
            lines.append(f"  {label}: {by_result[label]}")

    if len(resolved) > 0:
        win_rate = len(wins) / len(resolved) * 100
        avg_pnl = resolved["pnl_percent"].mean()
        avg_win = wins["pnl_percent"].mean() if len(wins) > 0 else 0
        avg_loss = losses["pnl_percent"].mean() if len(losses) > 0 else 0
        avg_dur = resolved["duration_hours"].mean()
        lines.append(f"Win rate: {win_rate:.1f}% ({len(wins)}/{len(resolved)})")
        lines.append(
            f"Avg PnL: {avg_pnl:+.2f}% | Avg win: {avg_win:+.2f}% | Avg loss: {avg_loss:+.2f}%"
        )
        lines.append(f"Avg duration: {avg_dur:.1f}h")

    return "\n".join(lines)


@mcp.tool()
def get_plan_detail(plan_id: int) -> str:
    """Get detailed info for a specific trading plan and its audit result."""
    plan = db.conn.execute(
        "SELECT * FROM trading_plans WHERE id = ?", [plan_id]
    ).fetchdf()

    if plan.empty:
        return f"Plan #{plan_id} not found."

    p = plan.iloc[0]
    lines = []
    lines.append(f"Plan #{plan_id}: {p['symbol']}")
    lines.append(
        f"Direction: {p['direction']} | Entry type: {p.get('entry_type', 'N/A')}"
    )
    lines.append(f"Entry: {p['entry_price']} | Stop: {p['stop_loss']}")
    lines.append(f"T1: {p['target_price']} | T2: {p.get('target_2', 'N/A')}")
    lines.append(
        f"Score: {p.get('score', 'N/A')} | Prob: {p.get('probability', 'N/A')}"
    )
    lines.append(f"Status: {p['status']}")
    lines.append(f"Created: {p['created_at']}")

    # Check for audit result
    result = db.conn.execute(
        "SELECT * FROM plan_results WHERE plan_id = ? ORDER BY evaluated_at DESC LIMIT 1",
        [plan_id],
    ).fetchdf()

    if not result.empty:
        r = result.iloc[0]
        lines.append(f"\nAudit result: {r['result']}")
        lines.append(
            f"PnL: {r['pnl_percent']:+.2f}% | Duration: {r['duration_hours']:.1f}h"
        )
        lines.append(f"Evaluated: {r['evaluated_at']}")
    else:
        lines.append("\nNo audit result yet.")

    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run()
