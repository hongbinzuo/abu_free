import importlib
import re
import sys
import textwrap
import time
from datetime import datetime, timedelta
from pathlib import Path

# Force unbuffered stdout
sys.stdout.reconfigure(line_buffering=True)

import matplotlib

matplotlib.use("Agg")

import os

import ccxt
import mplfinance as mpf
import pandas as pd
import signal_engine
from config import (
    CHARTS_SCAN_DIR,
    DB_CLEAN_DIR,
    DUCKDB_PATH,
    FONT_PATH,
    KNOWLEDGE_DB_DIR,
    MIN_PLAN_SCORE,
    SCAN_OUTPUT_DIR,
)
from db_manager import DBManager
from PIL import Image, ImageDraw, ImageFont
from trading_plan import generate_plan

# Configuration
CHART_DIR = CHARTS_SCAN_DIR
TIMEFRAME = "1h"
LIMIT = 100


def _get_scan_output_dir():
    """Create and return a timestamped scan output directory."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = SCAN_OUTPUT_DIR / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir

EXCHANGE_MAX_RETRIES = int(os.getenv("EXCHANGE_MAX_RETRIES", "3"))
EXCHANGE_BACKOFF_SECONDS = float(os.getenv("EXCHANGE_BACKOFF_SECONDS", "1.5"))
PER_SYMBOL_TIMEOUT_SECONDS = int(os.getenv("PER_SYMBOL_TIMEOUT_SECONDS", "120"))
MIN_LAST_VOLUME = float(os.getenv("MIN_LAST_VOLUME", "0"))
MIN_AVG_QUOTE_VOLUME_24H = float(os.getenv("MIN_AVG_QUOTE_VOLUME_24H", "5000"))
MIN_LAST_RANGE_PCT = float(os.getenv("MIN_LAST_RANGE_PCT", "0.02"))
MAX_CANDLE_STALENESS_HOURS = float(os.getenv("MAX_CANDLE_STALENESS_HOURS", "3.0"))

FILTER_PROFILES = {
    "balanced": {
        "min_score": MIN_PLAN_SCORE,
        "min_probability": 0.0,
        "min_rr": 0.0,
        "min_rules": 0,
        "min_matches": 0,
    },
    "strict": {
        "min_score": max(MIN_PLAN_SCORE, 0.40),
        "min_probability": 0.45,
        "min_rr": 1.2,
        "min_rules": 0,
        "min_matches": 0,
    },
}

STABLECOINS = [
    "USDT",
    "USDC",
    "FDUSD",
    "DAI",
    "TUSD",
    "USDE",
    "USDD",
    "BUSD",
    "HUSD",
    "GUSD",
    "PAX",
    "EURS",
]

# Ensure directories exist
CHART_DIR.mkdir(parents=True, exist_ok=True)

# Shared instances
db = None
exchange = ccxt.gateio(
    {
        "enableRateLimit": True,
        "timeout": 30000,
        "options": {"defaultType": "swap"},
    }
)


def _get_db():
    """Lazily open DB connection so long-running schedulers can release locks."""
    global db
    if db is None or db.conn is None:
        db = DBManager()
    return db


def _fmt_price(value):
    """Format price without scientific notation, trimming trailing zeros."""
    s = f"{value:.10f}"
    return s.rstrip("0").rstrip(".")


def _utcnow_naive():
    return pd.Timestamp.utcnow().tz_localize(None).to_pydatetime()


def _img_to_data_uri(path):
    """Convert an image file to a base64 data URI for embedding in HTML."""
    import base64

    try:
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")
        return f"data:image/png;base64,{data}"
    except Exception:
        return ""


def _call_exchange_with_retry(label, fn, *args, retries=EXCHANGE_MAX_RETRIES, **kwargs):
    """Call exchange API with exponential backoff retries."""
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_error = exc
            if attempt >= retries:
                break
            wait_s = EXCHANGE_BACKOFF_SECONDS * (2 ** (attempt - 1))
            print(
                f"  {label} failed (attempt {attempt}/{retries}): {exc}. "
                f"Retrying in {wait_s:.1f}s..."
            )
            time.sleep(wait_s)

    raise RuntimeError(f"{label} failed after {retries} attempts: {last_error}")


def _check_symbol_timeout(symbol, started_at, timeout_seconds, stage):
    """Soft timeout guard for per-symbol processing budget."""
    elapsed = time.monotonic() - started_at
    if elapsed > timeout_seconds:
        raise TimeoutError(
            f"{symbol} exceeded {timeout_seconds}s at stage '{stage}' "
            f"(elapsed={elapsed:.1f}s)"
        )
    if elapsed > timeout_seconds * 0.8:
        print(
            f"  ⚠ {symbol} using {elapsed:.0f}/{timeout_seconds}s "
            f"budget at stage '{stage}'"
        )


def _passes_filter_profile(plan, context, profile_name):
    """Apply profile-based quality filters for plan output volume/quality."""
    profile = FILTER_PROFILES.get(profile_name, FILTER_PROFILES["balanced"])
    rules_count = len(context.get("rules", [])) if context else 0
    matches_count = len(context.get("matches", [])) if context else 0

    checks = [
        (plan.score >= profile["min_score"], f"score<{profile['min_score']:.2f}"),
        (
            plan.probability >= profile["min_probability"],
            f"prob<{profile['min_probability']:.2f}",
        ),
        (
            plan.execution.risk_reward_2 >= profile["min_rr"],
            f"R:R<{profile['min_rr']:.2f}",
        ),
        (rules_count >= profile["min_rules"], f"rules<{profile['min_rules']}"),
        (matches_count >= profile["min_matches"], f"matches<{profile['min_matches']}"),
    ]

    failures = [msg for ok, msg in checks if not ok]
    return (len(failures) == 0), failures


def get_target_coins(rank_ranges):
    """
    Fetch coins based on specific rank ranges (e.g., 0-10, 100-110).
    Rank is determined by quote volume on Gate.io futures, excluding stablecoins.
    """
    print("Loading Gate.io futures markets...")
    try:
        _call_exchange_with_retry("load_markets", exchange.load_markets)
    except Exception as e:
        print(f"Failed to load markets: {e}")
        return []

    # Get all USDT-margined perpetual swap symbols
    swap_symbols = [
        s
        for s in exchange.symbols
        if s.endswith("/USDT:USDT") and exchange.markets[s].get("swap")
    ]
    print(f"Found {len(swap_symbols)} USDT swap pairs. Fetching tickers in batches...")

    # Fetch tickers in batches to avoid timeout
    all_tickers = {}
    batch_size = 100
    for i in range(0, len(swap_symbols), batch_size):
        batch = swap_symbols[i : i + batch_size]
        try:
            tickers = _call_exchange_with_retry(
                f"fetch_tickers batch {i}-{i + len(batch)}",
                exchange.fetch_tickers,
                batch,
            )
            all_tickers.update(tickers)
        except Exception as e:
            print(f"  Batch {i}-{i + len(batch)} failed: {e}")

    # Sort by quote volume
    sorted_pairs = sorted(
        all_tickers.items(),
        key=lambda x: x[1].get("quoteVolume", 0) or 0,
        reverse=True,
    )

    # Create a clean ranked list (excluding stablecoins/ETFs)
    ranked_symbols = []
    for symbol, _ in sorted_pairs:
        base_currency = symbol.split("/")[0]
        if base_currency in STABLECOINS:
            continue
        if (
            base_currency.endswith("3S")
            or base_currency.endswith("3L")
            or base_currency.endswith("5S")
            or base_currency.endswith("5L")
        ):
            continue
        ranked_symbols.append(symbol)

    print(f"Total valid ranked pairs: {len(ranked_symbols)}")

    target_coins = []
    for start, end in rank_ranges:
        if start < len(ranked_symbols):
            slice_end = min(end, len(ranked_symbols))
            chunk = ranked_symbols[start:slice_end]
            print(f"Adding Rank {start}-{slice_end}: {', '.join(chunk)}")
            target_coins.extend(chunk)
        else:
            print(f"Rank {start}-{end} is out of bounds (Max: {len(ranked_symbols)})")

    return target_coins


def get_all_perp_coins():
    """Fetch all USDT perpetual swap pairs from Gate.io, sorted by volume."""
    print("Loading Gate.io futures markets...")
    try:
        _call_exchange_with_retry("load_markets", exchange.load_markets)
    except Exception as e:
        print(f"Failed to load markets: {e}")
        return []

    swap_symbols = [
        s
        for s in exchange.symbols
        if s.endswith("/USDT:USDT") and exchange.markets[s].get("swap")
    ]
    print(f"Found {len(swap_symbols)} USDT swap pairs. Fetching tickers in batches...")

    all_tickers = {}
    batch_size = 100
    for i in range(0, len(swap_symbols), batch_size):
        batch = swap_symbols[i : i + batch_size]
        try:
            tickers = _call_exchange_with_retry(
                f"fetch_tickers batch {i}-{i + len(batch)}",
                exchange.fetch_tickers,
                batch,
            )
            all_tickers.update(tickers)
        except Exception as e:
            print(f"  Batch {i}-{i + len(batch)} failed: {e}")

    sorted_pairs = sorted(
        all_tickers.items(),
        key=lambda x: x[1].get("quoteVolume", 0) or 0,
        reverse=True,
    )

    ranked_symbols = []
    for symbol, _ in sorted_pairs:
        base_currency = symbol.split("/")[0]
        if base_currency in STABLECOINS:
            continue
        if (
            base_currency.endswith("3S")
            or base_currency.endswith("3L")
            or base_currency.endswith("5S")
            or base_currency.endswith("5L")
        ):
            continue
        ranked_symbols.append(symbol)

    print(f"Total perp pairs to scan: {len(ranked_symbols)}")
    return ranked_symbols


def _timeframe_to_timedelta(timeframe):
    """Convert CCXT timeframe strings (e.g., 1h/1d) to timedeltas."""
    m = re.match(r"^(\d+)([mhdw])$", timeframe)
    if not m:
        return timedelta(hours=2)

    n = int(m.group(1))
    unit = m.group(2)
    if unit == "m":
        return timedelta(minutes=n)
    if unit == "h":
        return timedelta(hours=n)
    if unit == "d":
        return timedelta(days=n)
    if unit == "w":
        return timedelta(weeks=n)
    return timedelta(hours=2)


def _freshness_window(timeframe):
    """Allow a small grace window beyond candle duration before refetching."""
    base = _timeframe_to_timedelta(timeframe)
    buffered = timedelta(seconds=base.total_seconds() * 1.2)
    return max(buffered, timedelta(minutes=5))


def get_candle_data(symbol, timeframe, limit=LIMIT):
    dbm = _get_db()
    # Check DB cache first
    df = dbm.get_candles(symbol, timeframe, limit=limit)

    if not df.empty:
        last_ts = pd.Timestamp(df.index.max()).to_pydatetime().replace(tzinfo=None)
        if last_ts > _utcnow_naive() - _freshness_window(timeframe):
            return df

    # Fetch from API
    print(f"Fetching fresh data for {symbol} ({timeframe})...")
    try:
        ohlcv = _call_exchange_with_retry(
            f"fetch_ohlcv {symbol} {timeframe}",
            exchange.fetch_ohlcv,
            symbol,
            timeframe,
            limit=limit,
        )

        df = pd.DataFrame(
            ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)

        # Save to DB
        dbm.save_candles(symbol, timeframe, df)

        return df
    except Exception as e:
        print(f"Error fetching {symbol} ({timeframe}): {e}")
        return None


HTF_TIMEFRAME = "1d"
HTF_LIMIT = 200


def get_htf_candles(symbol):
    """Fetch higher timeframe (daily) candles for structure analysis."""
    return get_candle_data(symbol, HTF_TIMEFRAME, limit=HTF_LIMIT)


def calculate_indicators(df):
    # ATR(14)
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    atr = true_range.rolling(14).mean().iloc[-1]

    # Recent Swing High/Low (20 periods)
    swing_high = df["high"].rolling(20).max().iloc[-1]
    swing_low = df["low"].rolling(20).min().iloc[-1]

    return atr, swing_high, swing_low


def _passes_market_quality_filters(df, symbol):
    """
    Ensure a symbol is tradable enough for live signal generation.
    Filters out stale candles, zero-volume bars, and very low-liquidity symbols.
    """
    if df is None or df.empty:
        return False, "empty_df"

    last_ts = pd.Timestamp(df.index[-1]).to_pydatetime().replace(tzinfo=None)
    staleness_h = (_utcnow_naive() - last_ts).total_seconds() / 3600.0
    if staleness_h > MAX_CANDLE_STALENESS_HOURS:
        return False, f"stale_candle>{MAX_CANDLE_STALENESS_HOURS:.1f}h ({staleness_h:.1f}h)"

    last_bar = df.iloc[-1]
    last_vol = float(last_bar["volume"])
    if last_vol <= MIN_LAST_VOLUME:
        return False, f"last_volume<=min ({last_vol:.2f}<={MIN_LAST_VOLUME:.2f})"

    avg_quote_vol_24h = float((df["close"] * df["volume"]).tail(24).mean())
    if avg_quote_vol_24h < MIN_AVG_QUOTE_VOLUME_24H:
        return False, (
            f"avg_quote_vol_24h<{MIN_AVG_QUOTE_VOLUME_24H:.0f} "
            f"({avg_quote_vol_24h:.0f})"
        )

    close = float(last_bar["close"])
    last_range_pct = (
        (float(last_bar["high"]) - float(last_bar["low"])) / close * 100.0
        if close > 0
        else 0.0
    )
    if last_range_pct < MIN_LAST_RANGE_PCT:
        return False, (
            f"last_range_pct<{MIN_LAST_RANGE_PCT:.3f}% "
            f"({last_range_pct:.4f}%)"
        )

    return True, ""


def generate_chart(df, symbol):
    safe_name = symbol.replace("/", "_").replace(":", "_")
    filename = CHART_DIR / f"{safe_name}_{TIMEFRAME}.png"

    mc = mpf.make_marketcolors(
        up="white", down="black", edge="black", wick="black", volume="gray"
    )
    s = mpf.make_mpf_style(
        marketcolors=mc, gridstyle=":", rc={"axes.facecolor": "white"}
    )

    ema = df["close"].ewm(span=20).mean()
    apds = [mpf.make_addplot(ema, color="black", width=1.0)]

    mpf.plot(
        df,
        type="candle",
        style=s,
        addplot=apds,
        volume=False,
        axisoff=True,
        savefig=dict(fname=str(filename), dpi=100, bbox_inches="tight", pad_inches=0),
    )
    return str(filename)


def generate_pdf_report(candidates, output_path="scan_report.pdf"):
    pages = []
    font_path = str(FONT_PATH)
    try:
        font_title = ImageFont.truetype(font_path, 28)
        font_header = ImageFont.truetype(font_path, 18)
        font_text = ImageFont.truetype(font_path, 14)
        font_small = ImageFont.truetype(font_path, 12)
        font_tiny = ImageFont.truetype(font_path, 10)
    except:
        print("Warning: Chinese font not found, using default.")
        font_title = ImageFont.load_default()
        font_header = font_title
        font_text = font_title
        font_small = font_title
        font_tiny = font_title

    for c in candidates:
        try:
            setup = c["setup"]
            chart_img = Image.open(c["chart_path"])

            # Load reference chart thumbnails
            ref_imgs = []
            for sc in setup.get("similar_charts", []):
                cp = sc.get("chart_path", "")
                if cp:
                    try:
                        ref_imgs.append(Image.open(cp))
                    except Exception:
                        pass

            # Calculate page height dynamically
            page_width = 1100
            margin_x = 40
            chart_w = page_width - 2 * margin_x
            aspect = chart_img.height / chart_img.width
            chart_h = int(chart_w * aspect)

            # Estimate height for reference charts section
            ref_chart_h = 0
            if ref_imgs:
                ref_thumb_h = 150
                ref_chart_h = 40 + len(ref_imgs) * (ref_thumb_h + 100)

            # Estimate height for rules section
            rules_h = 40
            for tr in setup.get("trading_rules", []):
                lines = textwrap.wrap(tr["text"], width=90)
                rules_h += len(lines) * 16 + 30

            page_height = chart_h + 350 + ref_chart_h + rules_h + 100
            page = Image.new("RGB", (page_width, page_height), "white")
            draw = ImageDraw.Draw(page)
            y = 30

            # 1. Header
            draw.text(
                (margin_x, y),
                f"交易对: {c['symbol']}",
                fill="#1a237e",
                font=font_title,
            )
            y += 45
            draw.text(
                (margin_x, y),
                f"当前价格: {c['price']} | {_risk_header_text(setup)} | {setup.get('analysis_notes', '')}",
                fill="#333333",
                font=font_small,
            )
            y += 25

            # 2. Chart
            chart_resized = chart_img.resize((chart_w, chart_h))
            page.paste(chart_resized, (margin_x, y))
            y += chart_h + 20

            # 3. Trading Plan Box
            plan_bg_h = 290
            draw.rectangle(
                [(margin_x, y), (page_width - margin_x, y + plan_bg_h)],
                fill="#f5f5f5",
                outline="#dddddd",
            )
            tx = margin_x + 20
            ty = y + 15
            draw.text(
                (tx, ty),
                "=== 交易计划 (Trading Plan) ===",
                fill="#d32f2f",
                font=font_header,
            )
            ty += 30
            draw.text(
                (tx, ty),
                f"策略方向: {setup['direction']}",
                fill="black",
                font=font_text,
            )
            ty += 22
            draw.text(
                (tx, ty), f"交易模式: {setup['strategy']}", fill="black", font=font_text
            )
            ty += 22
            draw.text(
                (tx, ty), f"建议入场: {setup['entry']}", fill="#2e7d32", font=font_text
            )
            ty += 22
            draw.text(
                (tx, ty),
                f"止损参考: {setup['stop_loss']}",
                fill="#c62828",
                font=font_text,
            )
            ty += 22
            draw.text(
                (tx, ty), f"止盈目标: {setup['target']}", fill="#1565c0", font=font_text
            )
            ty += 22
            # New fields
            score_val = setup.get("score", "")
            prob_val = setup.get("probability", "")
            rr_val = setup.get("risk_reward", "")
            if score_val or prob_val:
                draw.text(
                    (tx, ty),
                    f"评分: {score_val} | 概率: {prob_val} | R:R: {rr_val}",
                    fill="#6a1b9a",
                    font=font_text,
                )
                ty += 22
            pos_size = setup.get("position_size", "")
            if pos_size:
                draw.text(
                    (tx, ty),
                    f"建议仓位: ${pos_size:.0f}",
                    fill="black",
                    font=font_text,
                )
                ty += 22
            inv = setup.get("invalidation", "")
            if inv:
                draw.text(
                    (tx, ty),
                    f"失效条件: {inv}",
                    fill="#c62828",
                    font=font_text,
                )
            y += plan_bg_h + 20

            # 4. Similar Historical Charts
            similar_charts = setup.get("similar_charts", [])
            if similar_charts:
                draw.text(
                    (margin_x, y),
                    f"=== 相似历史图表 ({len(similar_charts)} matches) ===",
                    fill="#1a237e",
                    font=font_header,
                )
                y += 28

                for si, sc in enumerate(similar_charts):
                    # Reference chart thumbnail
                    ref_img = ref_imgs[si] if si < len(ref_imgs) else None
                    if ref_img:
                        thumb_w = 300
                        r_aspect = ref_img.height / ref_img.width
                        thumb_h = int(thumb_w * r_aspect)
                        thumb_h = min(thumb_h, 150)
                        ref_resized = ref_img.resize((thumb_w, thumb_h))
                        page.paste(ref_resized, (margin_x, y))
                        text_x = margin_x + thumb_w + 20
                    else:
                        text_x = margin_x
                        thumb_h = 0

                    # Notes text next to thumbnail
                    notes = sc.get("notes", "")
                    text_lines = 0
                    if notes:
                        wrapped = textwrap.wrap(notes, width=55)
                        for line in wrapped[:8]:
                            draw.text(
                                (text_x, y), line, fill="#333333", font=font_small
                            )
                            y += 16
                            text_lines += 1
                    else:
                        preview = sc.get("preview", "")
                        if preview:
                            draw.text(
                                (text_x, y),
                                preview[:100],
                                fill="#555555",
                                font=font_small,
                            )
                            y += 16
                            text_lines = 1

                    # Ensure y advances past the thumbnail
                    text_used = text_lines * 16
                    if thumb_h > text_used:
                        y += thumb_h - text_used
                    y += 15

            # 5. Trading Rules
            trading_rules = setup.get("trading_rules", [])
            if trading_rules:
                draw.text(
                    (margin_x, y),
                    f"=== 交易规则参考 ({len(trading_rules)} rules) ===",
                    fill="#1a237e",
                    font=font_header,
                )
                y += 28

                for ri, tr in enumerate(trading_rules):
                    source = tr.get("source", "")
                    page_num = tr.get("page", "")
                    ref_label = f"[{source}, p.{page_num}]" if source else ""
                    if ref_label:
                        draw.text(
                            (margin_x, y), ref_label, fill="#888888", font=font_tiny
                        )
                        y += 14

                    rule_text = tr.get("text", "")
                    wrapped = textwrap.wrap(rule_text, width=90)
                    for line in wrapped[:12]:
                        draw.text(
                            (margin_x + 10, y), line, fill="#333333", font=font_small
                        )
                        y += 16
                    y += 10

            pages.append(page)
        except Exception as e:
            print(f"Error generating page for {c['symbol']}: {e}")

    if pages:
        pages[0].save(
            output_path, "PDF", resolution=100.0, save_all=True, append_images=pages[1:]
        )
        print(f"\nPDF 报告已保存至: {output_path}")
    else:
        print("\n没有页面生成。")


def _format_price(price):
    """Format price with appropriate decimal places."""
    if price >= 1000:
        return f"{price:,.2f}"
    elif price >= 1:
        return f"{price:.4f}"
    elif price >= 0.001:
        return f"{price:.6f}"
    else:
        return f"{price:.8f}"


def _risk_header_text(setup):
    """Format the risk field shown in report headers."""
    max_loss = setup.get("max_loss_usd")
    if max_loss not in (None, ""):
        try:
            return f"MaxLoss: ${float(max_loss):.2f}"
        except (TypeError, ValueError):
            return f"MaxLoss: {max_loss}"

    atr = setup.get("atr")
    if atr not in (None, ""):
        return f"ATR: {atr}"

    return "Risk: N/A"


def _compute_coin_metrics(df):
    """Compute technical metrics from a candle DataFrame."""
    close = df["close"]
    high = df["high"]
    low = df["low"]

    last_price = close.iloc[-1]

    # ATR(14)
    atr, swing_high, swing_low = calculate_indicators(df)

    # EMA20
    ema20 = close.ewm(span=20).mean().iloc[-1]

    # 24h change (last 24 candles for 1h timeframe)
    if len(close) >= 24:
        price_24h_ago = close.iloc[-24]
        change_24h = (last_price - price_24h_ago) / price_24h_ago * 100
    else:
        change_24h = 0.0

    # Average volume (last 24 candles)
    avg_vol = df["volume"].tail(24).mean()

    # Price vs EMA20
    ema_diff_pct = (last_price - ema20) / ema20 * 100

    # Range position (0=at swing low, 100=at swing high)
    price_range = swing_high - swing_low
    if price_range > 0:
        range_pos = (last_price - swing_low) / price_range * 100
    else:
        range_pos = 50.0

    return {
        "price": last_price,
        "atr": atr,
        "atr_pct": atr / last_price * 100,
        "ema20": ema20,
        "ema_diff_pct": ema_diff_pct,
        "swing_high": swing_high,
        "swing_low": swing_low,
        "change_24h": change_24h,
        "avg_vol": avg_vol,
        "range_pos": range_pos,
    }


def generate_report_from_db(output_path=None):
    """Generate trading plan PDF report for all coins from DB data."""
    if output_path is None:
        out_dir = _get_scan_output_dir()
        output_path = out_dir / "scan_report.pdf"
    print("Reading candle data from DB...")
    report_db = DBManager()
    symbols = report_db.conn.execute(
        "SELECT DISTINCT symbol FROM candles ORDER BY symbol"
    ).fetchall()
    symbols = [s[0] for s in symbols]
    print(f"Found {len(symbols)} symbols in DB.")

    candidates = []
    for i, sym in enumerate(symbols):
        df = report_db.get_candles(sym, TIMEFRAME, limit=LIMIT)
        if df is None or len(df) < 20:
            print(f"  Skipping {sym}: not enough data")
            continue

        # Find chart file
        safe_name = sym.replace("/", "_").replace(":", "_")
        chart_path = CHART_DIR / f"{safe_name}_{TIMEFRAME}.png"
        if not chart_path.exists():
            print(f"  Skipping {sym}: no chart file")
            continue

        try:
            # Fetch HTF candles from DB
            htf_df = report_db.get_candles(sym, HTF_TIMEFRAME, limit=HTF_LIMIT)
            if htf_df.empty:
                htf_df = None

            # Generate structured plan (no signal_engine context in DB-only mode)
            plan = generate_plan(sym, TIMEFRAME, df, htf_df)

            if plan is None:
                print(f"  [{i + 1}/{len(symbols)}] {sym} -> 评分不足，跳过")
                continue

            candidates.append(_plan_to_candidate(plan, str(chart_path), None))
            print(
                f"  [{i + 1}/{len(symbols)}] {sym} -> {plan.execution.direction} "
                f"(score: {plan.score})"
            )
        except Exception as e:
            print(f"  Error for {sym}: {e}")

    if not candidates:
        print("No candidates to generate report.")
        return

    print(f"\nGenerating PDF with {len(candidates)} trading plans...")
    generate_pdf_report(candidates, output_path)


def _load_fonts():
    font_path = str(FONT_PATH)
    try:
        return {
            "title": ImageFont.truetype(font_path, 28),
            "header": ImageFont.truetype(font_path, 18),
            "text": ImageFont.truetype(font_path, 14),
            "small": ImageFont.truetype(font_path, 12),
            "table": ImageFont.truetype(font_path, 11),
        }
    except Exception:
        print("Warning: Chinese font not found, using default.")
        d = ImageFont.load_default()
        return {"title": d, "header": d, "text": d, "small": d, "table": d}


def _build_summary_pages(all_metrics):
    """Build summary overview pages listing all coins with key metrics."""
    fonts = _load_fonts()
    pages = []
    page_width = 1200
    margin_x = 40
    row_height = 22
    header_height = 120
    rows_per_page = 40

    for page_idx in range(0, len(all_metrics), rows_per_page):
        batch = all_metrics[page_idx : page_idx + rows_per_page]
        page_height = header_height + (len(batch) + 2) * row_height + 60
        page = Image.new("RGB", (page_width, page_height), "white")
        draw = ImageDraw.Draw(page)
        y = 30

        # Title
        if page_idx == 0:
            draw.text(
                (margin_x, y),
                f"Market Scan Report - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                fill="#1a237e",
                font=fonts["title"],
            )
            y += 45
            draw.text(
                (margin_x, y),
                f"Total: {len(all_metrics)} symbols | Timeframe: {TIMEFRAME} | Sorted by 24h Change",
                fill="#333333",
                font=fonts["header"],
            )
        else:
            draw.text(
                (margin_x, y),
                f"Market Scan Report (cont. page {page_idx // rows_per_page + 1})",
                fill="#1a237e",
                font=fonts["header"],
            )
        y += 35

        # Table header
        cols = [
            (margin_x, "Symbol", 180),
            (margin_x + 180, "Price", 130),
            (margin_x + 310, "24h Chg%", 80),
            (margin_x + 390, "ATR%", 70),
            (margin_x + 460, "EMA20 Diff%", 90),
            (margin_x + 550, "Swing High", 130),
            (margin_x + 680, "Swing Low", 130),
            (margin_x + 810, "Range Pos%", 80),
            (margin_x + 890, "Avg Vol", 120),
        ]
        draw.rectangle(
            [(margin_x, y), (page_width - margin_x, y + row_height)],
            fill="#e8eaf6",
        )
        for cx, label, _ in cols:
            draw.text((cx + 4, y + 3), label, fill="#1a237e", font=fonts["table"])
        y += row_height

        # Table rows
        for i, m in enumerate(batch):
            bg = "#ffffff" if i % 2 == 0 else "#f5f5f5"
            draw.rectangle(
                [(margin_x, y), (page_width - margin_x, y + row_height)],
                fill=bg,
            )

            chg_color = "#2e7d32" if m["change_24h"] >= 0 else "#c62828"
            ema_color = "#2e7d32" if m["ema_diff_pct"] >= 0 else "#c62828"

            draw.text(
                (cols[0][0] + 4, y + 3), m["symbol"], fill="black", font=fonts["table"]
            )
            draw.text(
                (cols[1][0] + 4, y + 3),
                _format_price(m["price"]),
                fill="black",
                font=fonts["table"],
            )
            draw.text(
                (cols[2][0] + 4, y + 3),
                f"{m['change_24h']:+.2f}%",
                fill=chg_color,
                font=fonts["table"],
            )
            draw.text(
                (cols[3][0] + 4, y + 3),
                f"{m['atr_pct']:.2f}%",
                fill="black",
                font=fonts["table"],
            )
            draw.text(
                (cols[4][0] + 4, y + 3),
                f"{m['ema_diff_pct']:+.2f}%",
                fill=ema_color,
                font=fonts["table"],
            )
            draw.text(
                (cols[5][0] + 4, y + 3),
                _format_price(m["swing_high"]),
                fill="black",
                font=fonts["table"],
            )
            draw.text(
                (cols[6][0] + 4, y + 3),
                _format_price(m["swing_low"]),
                fill="black",
                font=fonts["table"],
            )
            draw.text(
                (cols[7][0] + 4, y + 3),
                f"{m['range_pos']:.0f}%",
                fill="black",
                font=fonts["table"],
            )
            draw.text(
                (cols[8][0] + 4, y + 3),
                f"{m['avg_vol']:,.0f}",
                fill="black",
                font=fonts["table"],
            )
            y += row_height

        pages.append(page)

    return pages


def _build_coin_pages(all_metrics):
    """Build individual detail pages for each coin."""
    fonts = _load_fonts()
    pages = []
    page_width = 1000
    margin_x = 40

    for i, m in enumerate(all_metrics):
        if m["chart_path"] is None:
            continue

        try:
            chart_img = Image.open(m["chart_path"])
        except Exception as e:
            print(f"  Cannot open chart for {m['symbol']}: {e}")
            continue

        print(f"  [{i + 1}/{len(all_metrics)}] {m['symbol']}")

        chart_w = page_width - 2 * margin_x
        aspect = chart_img.height / chart_img.width
        chart_h = int(chart_w * aspect)
        chart_resized = chart_img.resize((chart_w, chart_h))

        page_height = chart_h + 420
        page = Image.new("RGB", (page_width, page_height), "white")
        draw = ImageDraw.Draw(page)
        y = 30

        # Header
        draw.text(
            (margin_x, y),
            m["symbol"],
            fill="#1a237e",
            font=fonts["title"],
        )
        y += 45

        price_str = _format_price(m["price"])
        chg_color = "#2e7d32" if m["change_24h"] >= 0 else "#c62828"
        draw.text(
            (margin_x, y),
            f"Price: {price_str}",
            fill="#333333",
            font=fonts["header"],
        )
        draw.text(
            (margin_x + 300, y),
            f"24h: {m['change_24h']:+.2f}%",
            fill=chg_color,
            font=fonts["header"],
        )
        y += 35

        # Chart
        page.paste(chart_resized, (margin_x, y))
        y += chart_h + 20

        # Indicators box
        _draw_indicators_box(draw, m, margin_x, y, page_width, fonts)

        pages.append(page)

    return pages


def _draw_indicators_box(draw, m, margin_x, y, page_width, fonts):
    """Draw the technical indicators box on a coin page."""
    box_h = 180
    draw.rectangle(
        [(margin_x, y), (page_width - margin_x, y + box_h)],
        fill="#f5f5f5",
        outline="#dddddd",
    )

    tx = margin_x + 20
    ty = y + 15

    draw.text(
        (tx, ty),
        "Technical Indicators",
        fill="#1a237e",
        font=fonts["header"],
    )
    ty += 30

    # Left column
    left_x = tx
    draw.text(
        (left_x, ty),
        f"ATR(14): {_format_price(m['atr'])} ({m['atr_pct']:.2f}%)",
        fill="black",
        font=fonts["text"],
    )
    ty += 22
    draw.text(
        (left_x, ty),
        f"EMA(20): {_format_price(m['ema20'])}",
        fill="black",
        font=fonts["text"],
    )
    ty += 22
    ema_color = "#2e7d32" if m["ema_diff_pct"] >= 0 else "#c62828"
    ema_label = "Above" if m["ema_diff_pct"] >= 0 else "Below"
    draw.text(
        (left_x, ty),
        f"Price vs EMA: {ema_label} ({m['ema_diff_pct']:+.2f}%)",
        fill=ema_color,
        font=fonts["text"],
    )

    # Right column
    right_x = margin_x + 480
    ry = y + 45
    draw.text(
        (right_x, ry),
        f"Swing High(20): {_format_price(m['swing_high'])}",
        fill="black",
        font=fonts["text"],
    )
    ry += 22
    draw.text(
        (right_x, ry),
        f"Swing Low(20): {_format_price(m['swing_low'])}",
        fill="black",
        font=fonts["text"],
    )
    ry += 22
    draw.text(
        (right_x, ry),
        f"Range Position: {m['range_pos']:.0f}%",
        fill="black",
        font=fonts["text"],
    )
    ry += 22
    draw.text(
        (right_x, ry),
        f"Avg Volume(24h): {m['avg_vol']:,.0f}",
        fill="#555555",
        font=fonts["text"],
    )


def generate_html_report(candidates, output_path=HTML_REPORT_PATH):
    """Generate an HTML trading plan report with embedded chart images."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    html_parts = []

    # HTML head and CSS
    html_parts.append(f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Trading Plan Report - {timestamp}</title>
<style>
body {{ font-family: 'Microsoft YaHei', sans-serif; background: #f8f9fa; margin: 0; padding: 20px; }}
.header {{ text-align: center; padding: 20px; background: #1a237e; color: white; border-radius: 8px; margin-bottom: 30px; }}
.coin-card {{ background: white; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-bottom: 30px; overflow: hidden; }}
.coin-title {{ background: #1a237e; color: white; padding: 15px 20px; font-size: 20px; }}
.coin-subtitle {{ color: #ccc; font-size: 14px; margin-top: 5px; }}
.coin-body {{ padding: 20px; }}
.chart-img {{ width: 100%; max-width: 900px; border: 1px solid #ddd; border-radius: 4px; }}
.plan-box {{ background: #f5f5f5; border: 1px solid #ddd; border-radius: 6px; padding: 15px 20px; margin: 15px 0; }}
.plan-box h3 {{ color: #d32f2f; margin: 0 0 10px 0; }}
.plan-row {{ margin: 5px 0; font-size: 14px; }}
.entry {{ color: #2e7d32; }}
.stop {{ color: #c62828; }}
.target {{ color: #1565c0; }}
.section-title {{ color: #1a237e; font-size: 16px; font-weight: bold; margin: 20px 0 10px 0; border-bottom: 2px solid #1a237e; padding-bottom: 5px; }}
.ref-chart {{ display: flex; gap: 15px; margin: 10px 0; padding: 10px; background: #fafafa; border: 1px solid #eee; border-radius: 4px; }}
.ref-chart img {{ width: 280px; height: auto; border: 1px solid #ddd; border-radius: 4px; flex-shrink: 0; }}
.ref-chart .notes {{ font-size: 12px; color: #333; line-height: 1.6; }}
.rule-box {{ background: #fafafa; border-left: 3px solid #1a237e; padding: 10px 15px; margin: 8px 0; font-size: 13px; line-height: 1.6; }}
.rule-source {{ color: #888; font-size: 11px; margin-bottom: 4px; }}
</style>
</head>
<body>
<div class="header">
<h1>Trading Plan Report</h1>
<p>{timestamp} | {len(candidates)} signals | Timeframe: {TIMEFRAME}</p>
</div>
""")

    _build_html_cards(html_parts, candidates)

    html_parts.append("</body></html>")

    with open(str(output_path), "w", encoding="utf-8") as f:
        f.write("\n".join(html_parts))
    print(f"HTML report saved to: {output_path}")


def _build_html_cards(html_parts, candidates):
    """Build HTML cards for each candidate."""
    for c in candidates:
        setup = c["setup"]
        chart_path = c["chart_path"]
        chart_src = _img_to_data_uri(chart_path)

        html_parts.append(f"""<div class="coin-card">
<div class="coin-title">{c["symbol"]}
<div class="coin-subtitle">Price: {c["price"]} | {_risk_header_text(setup)} | {setup.get("analysis_notes", "")}</div>
</div>
<div class="coin-body">
<img class="chart-img" src="{chart_src}" alt="{c["symbol"]} chart">
""")
        # Trading plan box
        _build_html_plan(html_parts, setup)
        # Similar charts section
        _build_html_similar_charts(html_parts, setup)
        # Trading rules section
        _build_html_rules(html_parts, setup)

        html_parts.append("</div></div>")


def _build_html_plan(html_parts, setup):
    """Build the trading plan HTML box."""
    score_val = setup.get("score", "")
    prob_val = setup.get("probability", "")
    rr_val = setup.get("risk_reward", "")
    pos_size = setup.get("position_size", "")
    inv = setup.get("invalidation", "")

    extra_rows = ""
    if score_val or prob_val:
        extra_rows += f'<div class="plan-row" style="color:#6a1b9a">评分: {score_val} | 概率: {prob_val} | R:R: {rr_val}</div>\n'
    if pos_size:
        extra_rows += f'<div class="plan-row">建议仓位: ${pos_size:.0f}</div>\n'
    if inv:
        extra_rows += f'<div class="plan-row stop">失效条件: {inv}</div>\n'

    html_parts.append(f"""<div class="plan-box">
<h3>=== 交易计划 (Trading Plan) ===</h3>
<div class="plan-row">策略方向: {setup["direction"]}</div>
<div class="plan-row">交易模式: {setup["strategy"]}</div>
<div class="plan-row entry">建议入场: {setup["entry"]}</div>
<div class="plan-row stop">止损参考: {setup["stop_loss"]}</div>
<div class="plan-row target">止盈目标: {setup["target"]}</div>
{extra_rows}</div>""")


def _build_html_similar_charts(html_parts, setup):
    """Build the similar historical charts HTML section."""
    similar = setup.get("similar_charts", [])
    if not similar:
        return
    html_parts.append(
        f'<div class="section-title">相似历史图表 ({len(similar)} matches)</div>'
    )
    for sc in similar:
        chart_path = sc.get("chart_path", "")
        notes = sc.get("notes", "")
        preview = sc.get("preview", "")
        img_html = ""
        if chart_path and os.path.exists(chart_path):
            src = _img_to_data_uri(chart_path)
            img_html = f'<img src="{src}" alt="reference chart">'
        text = notes if notes else preview
        text_escaped = text.replace("&", "&amp;").replace("<", "&lt;")
        html_parts.append(f"""<div class="ref-chart">
{img_html}
<div class="notes">{text_escaped}</div>
</div>""")


def _build_html_rules(html_parts, setup):
    """Build the trading rules HTML section."""
    rules = setup.get("trading_rules", [])
    if not rules:
        return
    html_parts.append(
        f'<div class="section-title">交易规则参考 ({len(rules)} rules)</div>'
    )
    for tr in rules:
        source = tr.get("source", "")
        page = tr.get("page", "")
        text = tr.get("text", "")
        text_escaped = text.replace("&", "&amp;").replace("<", "&lt;")
        src_label = f"[{source}, p.{page}]" if source else ""
        html_parts.append(f"""<div class="rule-box">
<div class="rule-source">{src_label}</div>
{text_escaped}
</div>""")


def generate_txt_report(candidates, output_path=TXT_REPORT_PATH):
    """Generate a plain text trading plan report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = []
    lines.append("=" * 70)
    lines.append(f"  TRADING PLAN REPORT - {timestamp}")
    lines.append(f"  {len(candidates)} signals | Timeframe: {TIMEFRAME}")
    lines.append("=" * 70)

    for i, c in enumerate(candidates):
        setup = c["setup"]
        lines.append("")
        lines.append(f"[{i + 1}/{len(candidates)}] {c['symbol']}")
        lines.append(f"  Price: {c['price']}  |  {_risk_header_text(setup)}")
        lines.append(f"  {setup.get('analysis_notes', '')}")
        lines.append("-" * 50)
        _build_txt_plan(lines, setup)
        _build_txt_similar(lines, setup)
        _build_txt_rules(lines, setup)
        lines.append("=" * 70)

    with open(str(output_path), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"TXT report saved to: {output_path}")


def _build_txt_plan(lines, setup):
    lines.append("  [Trading Plan]")
    lines.append(f"    Direction: {setup['direction']}")
    lines.append(f"    Strategy:  {setup['strategy']}")
    lines.append(f"    Entry:     {setup['entry']}")
    lines.append(f"    Stop Loss: {setup['stop_loss']}")
    lines.append(f"    Target:    {setup['target']}")
    score_val = setup.get("score", "")
    prob_val = setup.get("probability", "")
    rr_val = setup.get("risk_reward", "")
    if score_val or prob_val:
        lines.append(f"    Score: {score_val} | Prob: {prob_val} | R:R: {rr_val}")
    pos_size = setup.get("position_size", "")
    if pos_size:
        lines.append(f"    Position:  ${pos_size:.0f}")
    inv = setup.get("invalidation", "")
    if inv:
        lines.append(f"    Invalid:   {inv}")


def _build_txt_similar(lines, setup):
    similar = setup.get("similar_charts", [])
    if not similar:
        return
    lines.append(f"  [Similar Charts: {len(similar)} matches]")
    for si, sc in enumerate(similar):
        notes = sc.get("notes", "") or sc.get("preview", "")
        wrapped = textwrap.wrap(notes[:400], width=60)
        lines.append(f"    Match {si + 1}:")
        for line in wrapped:
            lines.append(f"      {line}")


def _build_txt_rules(lines, setup):
    rules = setup.get("trading_rules", [])
    if not rules:
        return
    lines.append(f"  [Trading Rules: {len(rules)} rules]")
    for ri, tr in enumerate(rules):
        source = tr.get("source", "")
        page = tr.get("page", "")
        text = tr.get("text", "")
        ref = f" [{source}, p.{page}]" if source else ""
        lines.append(f"    Rule {ri + 1}{ref}:")
        wrapped = textwrap.wrap(text[:400], width=60)
        for line in wrapped:
            lines.append(f"      {line}")


def _plan_to_candidate(plan, chart_path, context):
    """Convert a TradingPlan to the candidate dict format used by report generators."""
    ex = plan.execution
    setup = {
        "direction": ex.direction,
        "strategy": f"{plan.structure.cycle} ({plan.structure.cycle_position})",
        "entry": f"{ex.entry_type} @ {_fmt_price(ex.entry_price)}",
        "stop_loss": f"{_fmt_price(ex.stop_loss)} ({ex.stop_reason})",
        "target": f"T1: {_fmt_price(ex.target_1)} | T2: {_fmt_price(ex.target_2)} ({ex.target_reason})",
        "max_loss_usd": plan.risk.max_loss_usd,
        "analysis_notes": plan.analysis_summary,
        "similar_charts": [],
        "trading_rules": [],
        "score": plan.score,
        "probability": plan.probability,
        "risk_reward": ex.risk_reward_2,
        "position_size": plan.risk.position_size_usd,
        "invalidation": plan.invalidation.reason,
    }

    # Populate similar charts from context
    for m in plan.visual_matches:
        notes_text = ""
        notes_path = m.get("notes_path", "")
        if notes_path:
            try:
                with open(notes_path, "r", encoding="utf-8") as f:
                    notes_text = f.read().strip()
            except Exception:
                pass
        setup["similar_charts"].append(
            {
                "preview": m.get("preview_text", "")[:200],
                "notes": notes_text[:500],
                "chart_path": m.get("chart_path", ""),
            }
        )

    # Populate trading rules from context
    for r in plan.knowledge_rules:
        setup["trading_rules"].append(
            {
                "text": r.get("text", "")[:500],
                "source": r.get("source", ""),
                "page": r.get("page", ""),
            }
        )

    return {
        "symbol": plan.symbol,
        "price": plan.execution.entry_price,
        "patterns": [p for p in (context.get("patterns", []) if context else [])],
        "context": context,
        "chart_path": chart_path,
        "setup": setup,
        "plan": plan,
    }


def _check_dependency(module_name):
    try:
        import importlib.util

        spec = importlib.util.find_spec(module_name)
        if spec is None:
            return False, "not installed"
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def run_healthcheck():
    """Run readiness checks for dependencies, indexes, DB, and exchange."""
    print("=== Abu Scanner Healthcheck ===")
    checks = []

    print("\n[1/4] Python dependencies")
    deps = [
        "ccxt",
        "duckdb",
        "faiss",
        "mplfinance",
        "numpy",
        "pandas",
        "PIL",
        "sentence_transformers",
    ]
    for dep in deps:
        ok, detail = _check_dependency(dep)
        checks.append((ok, f"dep:{dep}", detail))
        status = "OK" if ok else "FAIL"
        print(f"  {status:4} {dep} {'' if ok else f'- {detail}'}")

    print("\n[2/4] Local index/data files")
    artifacts = [
        DB_CLEAN_DIR / "index.faiss",
        DB_CLEAN_DIR / "index_meta.json",
        KNOWLEDGE_DB_DIR / "knowledge.faiss",
        KNOWLEDGE_DB_DIR / "knowledge_meta.json",
        DUCKDB_PATH,
    ]
    for p in artifacts:
        ok = p.exists()
        detail = "present" if ok else "missing"
        checks.append((ok, f"file:{p.name}", detail))
        status = "OK" if ok else "FAIL"
        print(f"  {status:4} {p}")

    print("\n[3/4] DuckDB connectivity")
    db_ok = True
    db_detail = "ok"
    try:
        hc_db = DBManager()
        candles = hc_db.conn.execute("SELECT COUNT(*) FROM candles").fetchone()[0]
        plans = hc_db.conn.execute("SELECT COUNT(*) FROM trading_plans").fetchone()[0]
        print(f"  OK   candles={candles}, trading_plans={plans}")
        hc_db.close()
    except Exception as exc:
        db_ok = False
        db_detail = str(exc)
        print(f"  FAIL {exc}")
    checks.append((db_ok, "duckdb", db_detail))

    print("\n[4/5] Exchange reachability (Gate.io)")
    exch_ok = True
    exch_detail = "ok"
    try:
        _call_exchange_with_retry("healthcheck load_markets", exchange.load_markets)
        ping_symbol = "BTC/USDT:USDT"
        if ping_symbol not in exchange.markets:
            ping_symbol = next(iter(exchange.markets))
        _call_exchange_with_retry(
            f"healthcheck fetch_ticker {ping_symbol}",
            exchange.fetch_ticker,
            ping_symbol,
        )
        print(f"  OK   fetch_ticker {ping_symbol}")
    except Exception as exc:
        exch_ok = False
        exch_detail = str(exc)
        print(f"  FAIL {exc}")
    checks.append((exch_ok, "exchange", exch_detail))

    print("\n[5/5] QMD search engine (optional)")
    try:
        import qmd_client

        qmd_ok = qmd_client.is_available()
        if qmd_ok:
            print("  OK   QMD indexed and available")
        else:
            print("  WARN QMD installed but no indexed documents")
    except Exception as exc:
        qmd_ok = False
        print(f"  WARN QMD not available: {exc}")
    # QMD is optional (FAISS fallback exists), so don't add to failure checks

    failures = [c for c in checks if not c[0]]
    print("\n=== Healthcheck Summary ===")
    print(f"Passed: {len(checks) - len(failures)} / {len(checks)}")
    if failures:
        print("Failed checks:")
        for _, name, detail in failures:
            print(f"  - {name}: {detail}")
    else:
        print("All checks passed.")

    return len(failures) == 0


def scan_market(profile="balanced", per_symbol_timeout=PER_SYMBOL_TIMEOUT_SECONDS):
    dbm = _get_db()
    if profile not in FILTER_PROFILES:
        print(f"Unknown profile '{profile}', falling back to 'balanced'.")
        profile = "balanced"

    try:
        target_coins = get_all_perp_coins()
        candidates = []

        if not target_coins:
            print("No target coins available; scan skipped.")
            return

        scan_start = datetime.now()
        print(
            f"\n[{scan_start:%Y-%m-%d %H:%M:%S}] "
            f"开始扫描 {len(target_coins)} 个目标币种 (Starting Scan)... "
            f"profile={profile}, symbol_timeout={per_symbol_timeout}s"
        )

        for i, symbol in enumerate(target_coins):
            print(
                f"[{datetime.now():%H:%M:%S}] [{i + 1}/{len(target_coins)}] 正在分析 {symbol}..."
            )
            started_at = time.monotonic()

            try:
                df = get_candle_data(symbol, TIMEFRAME)
                _check_symbol_timeout(symbol, started_at, per_symbol_timeout, "fetch_ltf")
                if df is None or len(df) < 20:
                    continue
                ok, reason = _passes_market_quality_filters(df, symbol)
                if not ok:
                    print(f"  -> [{datetime.now():%H:%M:%S}] 市场质量过滤跳过: {reason}")
                    continue

                # Fetch HTF candles for structure analysis
                htf_df = get_htf_candles(symbol)
                _check_symbol_timeout(
                    symbol, started_at, per_symbol_timeout, "fetch_htf"
                )
                if htf_df is not None and htf_df.empty:
                    htf_df = None

                chart_path = generate_chart(df, symbol)
                _check_symbol_timeout(
                    symbol, started_at, per_symbol_timeout, "render_chart"
                )

                context = signal_engine.analyze_chart(chart_path)
                _check_symbol_timeout(
                    symbol, started_at, per_symbol_timeout, "analyze_context"
                )

                # Generate structured trading plan
                plan = generate_plan(symbol, TIMEFRAME, df, htf_df, context)
                _check_symbol_timeout(
                    symbol, started_at, per_symbol_timeout, "build_plan"
                )

                if plan is None:
                    print(f"  -> [{datetime.now():%H:%M:%S}] 评分不足或无方向，跳过")
                    continue

                passed, failures = _passes_filter_profile(plan, context, profile)
                if not passed:
                    print(
                        f"  -> [{datetime.now():%H:%M:%S}] {profile}过滤未通过: {', '.join(failures)}"
                    )
                    continue

                # Save to DB
                if not dbm.has_recent_plan(symbol, hours=24):
                    plan_id = dbm.save_trading_plan(plan.to_dict())
                    print(
                        f"  -> [{datetime.now():%H:%M:%S}] 交易计划已保存 (ID: {plan_id}, "
                        f"Score: {plan.score}, Prob: {plan.probability})"
                    )

                candidates.append(_plan_to_candidate(plan, chart_path, context))

            except TimeoutError as e:
                print(f"  -> [{datetime.now():%H:%M:%S}] 超时跳过: {e}")
            except Exception as e:
                print(f"[{datetime.now():%H:%M:%S}] 分析失败 {symbol}: {e}")

        # Output Results
        scan_end = datetime.now()
        elapsed = (scan_end - scan_start).total_seconds()
        print(f"\n[{scan_end:%Y-%m-%d %H:%M:%S}] 扫描完成，耗时 {elapsed:.1f}s")
        print("=" * 50)
        print("扫描结果 (SCAN RESULTS)")
        print("=" * 50)

        if candidates:
            for c in candidates:
                p = c["plan"]
                ex = p.execution
                print(f"\n交易对: {c['symbol']}")
                print(
                    f"方向: {ex.direction} | 入场: {ex.entry_type} @ {_fmt_price(ex.entry_price)}"
                )
                print(f"止损: {_fmt_price(ex.stop_loss)} ({ex.stop_reason})")
                print(
                    f"目标: T1={_fmt_price(ex.target_1)} T2={_fmt_price(ex.target_2)} | R:R={ex.risk_reward_2}"
                )
                print(f"评分: {p.score} | 概率: {p.probability}")
                print(
                    f"仓位: ${p.risk.position_size_usd:.0f} | 最大亏损: ${p.risk.max_loss_usd:.0f}"
                )
                print(f"失效: {p.invalidation.reason}")
                print("-" * 30)
        else:
            print("未检测到符合条件的交易机会。")

        # Generate reports
        if candidates:
            out_dir = _get_scan_output_dir()
            print(f"\n正在生成交易计划报告 -> {out_dir}")
            generate_html_report(candidates, out_dir / "scan_report.html")
            generate_txt_report(candidates, out_dir / "scan_report.txt")
            generate_pdf_report(candidates, out_dir / "scan_report.pdf")
    finally:
        dbm.close()


def run_scheduler(profile="balanced", per_symbol_timeout=PER_SYMBOL_TIMEOUT_SECONDS):
    print("启动定时扫描任务 (Starting Scheduler)...")
    print("扫描频率: 每 1 小时 (Every 1 Hour)")
    print("目标排名: Top 10, 100-110, 300-310, 600-610, 1200-1210, 2000-2010")
    print(f"筛选配置: {profile} | 单币超时: {per_symbol_timeout}s")

    while True:
        try:
            print(f"\n=== 任务开始于 {datetime.now()} ===")
            scan_market(profile=profile, per_symbol_timeout=per_symbol_timeout)
            print(f"=== 任务完成于 {datetime.now()} ===")
        except Exception as e:
            print(f"任务执行出错: {e}")

        print("\n等待 1 小时后进行下一次扫描...")
        time.sleep(3600)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report", action="store_true", help="Generate report from DB data"
    )
    parser.add_argument(
        "--healthcheck", action="store_true", help="Run readiness checks and exit"
    )
    parser.add_argument(
        "--scan-once", action="store_true", help="Run one market scan and exit"
    )
    parser.add_argument(
        "--profile",
        choices=sorted(FILTER_PROFILES.keys()),
        default="balanced",
        help="Signal filtering profile",
    )
    parser.add_argument(
        "--symbol-timeout",
        type=int,
        default=PER_SYMBOL_TIMEOUT_SECONDS,
        help="Per-symbol processing timeout budget (seconds)",
    )
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help="Write output to log file (avoids Windows stdout buffering)",
    )
    args = parser.parse_args()

    if args.log:
        log_fh = open(args.log, "w", encoding="utf-8", buffering=1)
        sys.stdout = log_fh
        sys.stderr = log_fh

    if args.healthcheck:
        ok = run_healthcheck()
        raise SystemExit(0 if ok else 1)
    if args.report:
        generate_report_from_db()
    elif args.scan_once:
        scan_market(profile=args.profile, per_symbol_timeout=args.symbol_timeout)
    else:
        run_scheduler(profile=args.profile, per_symbol_timeout=args.symbol_timeout)
