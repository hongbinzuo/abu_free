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
from PIL import Image, ImageDraw, ImageFont

import signal_engine
from config import CHARTS_SCAN_DIR, FONT_PATH
from db_manager import DBManager

# Configuration
CHART_DIR = CHARTS_SCAN_DIR
TIMEFRAME = "1h"
LIMIT = 100
REPORT_PATH = Path("scan_report.pdf")
HTML_REPORT_PATH = Path("scan_report.html")
TXT_REPORT_PATH = Path("scan_report.txt")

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
db = DBManager()
exchange = ccxt.gateio(
    {
        "enableRateLimit": True,
        "timeout": 30000,
        "options": {"defaultType": "swap"},
    }
)


def get_target_coins(rank_ranges):
    """
    Fetch coins based on specific rank ranges (e.g., 0-10, 100-110).
    Rank is determined by quote volume on Gate.io futures, excluding stablecoins.
    """
    print("Loading Gate.io futures markets...")
    exchange.load_markets()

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
            tickers = exchange.fetch_tickers(batch)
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


def get_candle_data(symbol, timeframe):
    # Check cache first (valid for 5 minutes)
    five_mins_ago = datetime.now() - timedelta(minutes=5)

    # Check DB
    df = db.get_candles(symbol, timeframe, limit=LIMIT)

    if not df.empty:
        # Check freshness (naive check: last candle timestamp close to now?)
        # Or check 'fetched_at' if we stored it.
        # Since get_candles returns OHLCV, we might need to check the max timestamp
        last_ts = df.index.max()
        # If data is recent enough (e.g. within 1 hour for 1h timeframe)
        if last_ts > datetime.now() - timedelta(hours=2):
            return df

    # Fetch from API
    print(f"Fetching fresh data for {symbol}...")
    try:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=LIMIT)

        df = pd.DataFrame(
            ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)

        # Save to DB
        db.save_candles(symbol, timeframe, df)

        return df
    except Exception as e:
        print(f"Error fetching {symbol}: {e}")
        return None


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


def generate_trade_setup(
    symbol, price, patterns, atr, swing_high, swing_low, context=None
):
    setup = {}

    # Default: Range/Breakout
    direction = "中性 (Neutral)"
    strategy = "区间震荡 / 突破 (Range/Breakout)"

    if "wedge" in patterns:
        strategy = "楔形突破 (Wedge Breakout)"
        mid_point = (swing_high + swing_low) / 2
        if price < mid_point:
            direction = "看涨 (Bullish) - 潜在下降楔形"
        else:
            direction = "看跌 (Bearish) - 潜在上升楔形"

    elif "double bottom" in patterns:
        direction = "看涨 (Bullish)"
        strategy = "双底反转 (Double Bottom Reversal)"

    elif "double top" in patterns:
        direction = "看跌 (Bearish)"
        strategy = "双顶反转 (Double Top Reversal)"

    elif "trend" in patterns:
        if price > swing_low:
            direction = "跟随趋势 (Trend Following)"

    setup["direction"] = direction
    setup["strategy"] = strategy

    # Levels
    if "Bullish" in direction or direction == "中性 (Neutral)":
        setup["entry"] = f"突破 {swing_high:.4f} 或 回踩 {swing_low:.4f}"
        setup["stop_loss"] = f"{price - 2 * atr:.4f} (2xATR)"
        setup["target"] = f"{price + 3 * atr:.4f} (3xATR)"
    else:
        setup["entry"] = f"跌破 {swing_low:.4f} 或 反弹 {swing_high:.4f}"
        setup["stop_loss"] = f"{price + 2 * atr:.4f} (2xATR)"
        setup["target"] = f"{price - 3 * atr:.4f} (3xATR)"

    setup["atr"] = f"{atr:.4f}"

    # Build detailed analysis from knowledge base context
    setup["similar_charts"] = []
    setup["trading_rules"] = []
    setup["analysis_notes"] = ""

    if context:
        # Extract similar chart descriptions
        for m in context.get("matches", []):
            notes_path = m.get("notes_path", "")
            notes_text = ""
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

        # Extract trading rules with source
        for r in context.get("rules", []):
            setup["trading_rules"].append(
                {
                    "text": r.get("text", "")[:500],
                    "source": r.get("source", ""),
                    "page": r.get("page", ""),
                }
            )

        # Build analysis summary
        analysis_parts = []
        if patterns:
            analysis_parts.append(f"检测形态: {', '.join(patterns)}")
        if setup["similar_charts"]:
            analysis_parts.append(
                f"匹配到 {len(setup['similar_charts'])} 个历史相似图表"
            )
        if setup["trading_rules"]:
            analysis_parts.append(f"关联 {len(setup['trading_rules'])} 条交易规则")
        setup["analysis_notes"] = " | ".join(analysis_parts)

    return setup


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
                f"当前价格: {c['price']} | ATR: {setup['atr']} | {setup.get('analysis_notes', '')}",
                fill="#333333",
                font=font_small,
            )
            y += 25

            # 2. Chart
            chart_resized = chart_img.resize((chart_w, chart_h))
            page.paste(chart_resized, (margin_x, y))
            y += chart_h + 20

            # 3. Trading Plan Box
            plan_bg_h = 180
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


def generate_report_from_db(output_path=REPORT_PATH):
    """Generate trading plan PDF report for all coins from DB data."""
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
            atr, swing_high, swing_low = calculate_indicators(df)
            price = df["close"].iloc[-1]

            # Determine direction from EMA trend
            ema20 = df["close"].ewm(span=20).mean()
            ema_now = ema20.iloc[-1]
            ema_prev = ema20.iloc[-5]
            patterns = []
            if price > ema_now and ema_now > ema_prev:
                patterns.append("trend")
            elif price < ema_now and ema_now < ema_prev:
                patterns.append("trend")

            setup = generate_trade_setup(
                sym,
                price,
                patterns,
                atr,
                swing_high,
                swing_low,
            )

            # Only include coins with a directional signal
            if "Neutral" in setup["direction"]:
                print(f"  [{i + 1}/{len(symbols)}] {sym} -> Neutral, skipped")
                continue

            candidates.append(
                {
                    "symbol": sym,
                    "price": price,
                    "patterns": patterns,
                    "context": {"rules": []},
                    "chart_path": str(chart_path),
                    "setup": setup,
                }
            )
            print(f"  [{i + 1}/{len(symbols)}] {sym} -> {setup['direction']}")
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
        # Use relative path for images
        chart_rel = os.path.relpath(chart_path).replace("\\", "/")

        html_parts.append(f"""<div class="coin-card">
<div class="coin-title">{c["symbol"]}
<div class="coin-subtitle">Price: {c["price"]} | ATR: {setup["atr"]} | {setup.get("analysis_notes", "")}</div>
</div>
<div class="coin-body">
<img class="chart-img" src="{chart_rel}" alt="{c["symbol"]} chart">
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
    html_parts.append(f"""<div class="plan-box">
<h3>=== 交易计划 (Trading Plan) ===</h3>
<div class="plan-row">策略方向: {setup["direction"]}</div>
<div class="plan-row">交易模式: {setup["strategy"]}</div>
<div class="plan-row entry">建议入场: {setup["entry"]}</div>
<div class="plan-row stop">止损参考: {setup["stop_loss"]}</div>
<div class="plan-row target">止盈目标: {setup["target"]}</div>
</div>""")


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
            rel = os.path.relpath(chart_path).replace("\\", "/")
            img_html = f'<img src="{rel}" alt="reference chart">'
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
        lines.append(f"  Price: {c['price']}  |  ATR: {setup['atr']}")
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


def scan_market():
    # Define the requested rank ranges
    # Top 10, 100-110, 300-310, 600-610, 1200-1210, 2000-2010
    ranges = [(0, 10), (100, 110), (300, 310), (600, 610), (1200, 1210), (2000, 2010)]

    target_coins = get_target_coins(ranges)

    candidates = []

    print(f"\n开始扫描 {len(target_coins)} 个目标币种 (Starting Scan)...")
    for i, symbol in enumerate(target_coins):
        print(f"[{i + 1}/{len(target_coins)}] 正在分析 {symbol}...")
        df = get_candle_data(symbol, TIMEFRAME)
        if df is None or len(df) < 20:
            continue

        chart_path = generate_chart(df, symbol)

        # Analyze
        try:
            context = signal_engine.analyze_chart(chart_path)
            patterns = context["patterns"]

            # Keep if knowledge base returned matches or rules
            if context["matches"] or context["rules"] or patterns:
                # Calculate indicators for the plan
                atr, swing_high, swing_low = calculate_indicators(df)
                setup = generate_trade_setup(
                    symbol,
                    df["close"].iloc[-1],
                    patterns,
                    atr,
                    swing_high,
                    swing_low,
                    context,
                )

                # Save Plan to DB (skip if recent plan exists)
                if not db.has_recent_plan(symbol, hours=24):
                    plan_data = {
                        "symbol": symbol,
                        "pattern": ",".join(patterns) if patterns else "General",
                        "direction": setup["direction"],
                        "entry": setup["entry"],
                        "stop_loss": setup["stop_loss"],
                        "target": setup["target"],
                        "strategy": setup["strategy"],
                        "atr": atr,
                    }
                    plan_id = db.save_trading_plan(plan_data)
                    print(f"  -> 交易计划已保存 (ID: {plan_id})")

                candidates.append(
                    {
                        "symbol": symbol,
                        "price": df["close"].iloc[-1],
                        "patterns": patterns,
                        "context": context,
                        "chart_path": chart_path,
                        "setup": setup,
                    }
                )
        except Exception as e:
            print(f"分析失败 {symbol}: {e}")

    # Output Results
    print("\n" + "=" * 50)
    print("扫描结果 (SCAN RESULTS)")
    print("=" * 50)

    if candidates:
        for c in candidates:
            setup = c["setup"]
            print(f"\n交易对: {c['symbol']}")
            print(f"价格: {c['price']}")
            print(f"策略: {setup['strategy']} ({setup['direction']})")
            print(f"入场: {setup['entry']}")
            print(f"止损: {setup['stop_loss']}")
            print(f"止盈: {setup['target']}")
            print("-" * 30)
    else:
        print("未检测到特定形态。")

    # Generate reports for coins with detected opportunities
    if candidates:
        print("\n正在生成交易计划报告 (Generating trading plan reports)...")
        generate_html_report(candidates, HTML_REPORT_PATH)
        generate_txt_report(candidates, TXT_REPORT_PATH)
        generate_pdf_report(candidates, REPORT_PATH)


def run_scheduler():
    print("启动定时扫描任务 (Starting Scheduler)...")
    print("扫描频率: 每 1 小时 (Every 1 Hour)")
    print("目标排名: Top 10, 100-110, 300-310, 600-610, 1200-1210, 2000-2010")

    while True:
        try:
            print(f"\n=== 任务开始于 {datetime.now()} ===")
            scan_market()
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
    args = parser.parse_args()

    if args.report:
        generate_report_from_db()
    else:
        run_scheduler()
