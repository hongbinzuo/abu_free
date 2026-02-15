# Trading Plan Module Design Document

> Date: 2026-02-11
> Status: Draft
> Module: `src/trading_plan.py` (to be built)

## 1. Current System Assessment

### What Works
- Visual pattern matching (CLIP + FAISS) finds similar historical charts
- Keyword extraction detects patterns: wedge, double bottom, trend, climax, etc.
- Knowledge base retrieval from Brooks ebook & 方方土 notes
- Report generation (PDF/HTML/TXT)

### What's Missing
The current `generate_trade_setup()` in `market_scanner.py` produces a **mechanical template**, not a real trading plan. Key gaps:

| Gap | Current | Needed |
|-----|---------|--------|
| Market context | None | Multi-timeframe structure analysis |
| Entry logic | "Breakout swing high or pullback swing low" | Structure-based, signal bar qualified |
| Stop loss | Flat 2xATR | Based on actual support/resistance |
| Target | Flat 3xATR | Measured move, prior S/R levels |
| R:R ratio | Not calculated | Minimum 1:1 scalp, 1:2+ swing |
| Position sizing | None | Risk % per trade |
| Trade scoring | Every pattern gets a plan | Quality filter + probability score |
| LLM synthesis | Context dumped raw | Structured reasoning layer |

---

## 2. What Makes a Good Trading Plan (Brooks + 方方土)

### 2.1 Structure Analysis (市场结构)

Before any trade, identify:

- **Market cycle**: Breakout / Tight Channel / Broad Channel / Trading Range
  - 方方土: "四种类型: 突破(强趋势), 窄通道(强趋势), 宽通道(弱趋势), 震荡区间"
- **Trend direction on higher timeframe**
  - 1h plan must check daily structure
  - Daily plan must check weekly structure
- **Position in cycle**:
  - Early trend? (strong follow-through expected)
  - Exhaustive climax? (reversal likely)
  - 2nd leg? (方方土: "2nd Leg Trap - 在震荡区间中，第二段趋势看起来很强势，但很多都是陷阱")
- **Key levels**: EMA 20/50/100/200, prior swing highs/lows, gap levels

### 2.2 Setup (交易设置)

Not just "what pattern" but "pattern + context":

- **Pattern with context** (not just "wedge" but "wedge at bottom of broad bear channel after sell climax")
- **Signal bar quality**:
  - Big body, close near extreme, minimal bad tail
  - 方方土: "趋势K线 - 实体部分大，影线小，大阳线收在高位，大阴线收在低位"
  - Brooks: Ignore bull buy signal bars in tight bear channel (page 991)
- **Follow-through expectations**:
  - Need consecutive bars closing near highs/lows to confirm
  - 方方土: "做反转需要关注后续的FT，是否收盘价是连续的阳线收在一半以上"
- **Probability assessment**:
  - Brooks: LL DB (Lower Low Double Bottom) = 75% chance of 2-legged rally
  - Brooks: Failed BO below bear channel = 75% chance of reversal up
  - 方方土: "80% of breakout attempts fail"

### 2.3 Execution (执行)

- **Entry type**:
  - Stop order: market agrees with you (方方土: "市场最小程度同意你的观点")
  - Limit order: you disagree with market, buying pullback
  - Market order: strong conviction, chasing momentum
- **Entry price**: specific level, not a range
- **Stop loss**: based on structure, not ATR multiples
  - Below signal bar low (for longs)
  - Below swing low / support level
  - 方方土: "止损就是在保护账户的生命，活下去远远比巨额盈利更重要"
- **Target**: use measured move (MM), not arbitrary multiples
  - Prior support/resistance levels
  - MM from pattern (e.g., W bottom neckline to bottom distance, projected up)
  - 方方土: "强势的突破，至少会有60%的概率到MM的位置"
- **Scalp vs Swing distinction**:
  - 方方土 on wedge: "scalp + swing" strategy
  - Scalp: take partial profit at 1:1 R:R
  - Swing: hold remainder for MM target

### 2.4 Risk Management (风险管理)

- **Position sizing**: based on stop distance and account risk %
  - Formula: `position_size = (account * risk_pct) / stop_distance`
  - Default risk: 1-2% per trade
- **Maximum concurrent exposure**: no more than 3-5 correlated positions
  - Don't long 10 alts at the same time (all correlated to BTC)
- **Trailing stop**: move stop to breakeven after 1R profit
  - 方方土: "需要不断地移动你的保护性止损"
- **Time stop**: if trade doesn't move in your favor within N bars, scratch it

### 2.5 Invalidation (失效条件)

Every plan must define what makes it wrong:

- **Price invalidation**: "if price closes below $X, the setup fails"
- **Structure invalidation**: "if a new lower low forms, the W bottom is dead"
- **Time invalidation**: "if no follow-through within 10 bars, exit"
  - 方方土: "TBTL - 10 BARS 2 LEGS, 到了目标位之后，很可能会有两段，10K线的反弹"

---

## 3. Implementation Plan

### 3.1 New Module: `src/trading_plan.py`

Core class `TradingPlan` that replaces the current `generate_trade_setup()`:

```python
class TradingPlan:
    symbol: str
    timeframe: str
    
    # Structure
    market_cycle: str        # breakout / tight_channel / broad_channel / trading_range
    htf_trend: str           # bullish / bearish / neutral (higher timeframe)
    cycle_position: str      # early / middle / exhaustive
    
    # Setup
    pattern: str             # pattern + context description
    signal_quality: float    # 0-1 score
    probability: float       # estimated win rate
    
    # Execution
    direction: str           # long / short
    entry_type: str          # stop / limit / market
    entry_price: float
    stop_loss: float
    target_1: float          # scalp target
    target_2: float          # swing target (MM)
    risk_reward: float       # R:R ratio
    
    # Risk
    position_size: float
    risk_pct: float
    max_loss: float
    
    # Invalidation
    invalidation_price: float
    invalidation_reason: str
    time_stop_bars: int
    
    # Context (for LLM synthesis)
    visual_matches: list
    knowledge_rules: list
    analysis_summary: str
```

### 3.2 Key Functions to Build

```
1. analyze_structure(df, htf_df) -> MarketStructure
   - Classify market cycle (breakout/channel/range)
   - Determine higher timeframe trend
   - Identify position in cycle

2. find_key_levels(df) -> KeyLevels
   - EMAs (20/50/100/200)
   - Swing highs/lows
   - Support/resistance from prior structure
   - Gap levels

3. calculate_measured_move(pattern, levels) -> float
   - W bottom: neckline + (neckline - bottom)
   - Wedge: channel width projected
   - Channel breakout: channel height projected

4. score_setup(pattern, context, structure) -> float
   - Quality score 0-1 based on:
     - Pattern clarity
     - Context alignment (HTF agreement)
     - Signal bar quality
     - Knowledge base probability match

5. generate_plan(symbol, df, htf_df, context) -> TradingPlan
   - Orchestrates all above functions
   - Produces complete actionable plan
```

### 3.3 Integration with Existing Pipeline

```
Current flow:
  market_scanner.py -> signal_engine.py -> generate_trade_setup()

New flow:
  market_scanner.py -> signal_engine.py -> trading_plan.py -> generate_plan()
                                                           -> score_setup()
                                                           -> filter low-quality plans
```

Changes needed:
- `market_scanner.py`: fetch HTF candles (daily) alongside 1h candles
- `signal_engine.py`: pass richer context (not just keywords)
- `trading_plan.py`: new module, replaces `generate_trade_setup()`
- `db_manager.py`: extend `trading_plans` table with new fields

### 3.4 Example Output: LINK/USDT Trading Plan

```
Symbol:         LINK/USDT
Timeframe:      1D
HTF Trend:      Bearish (weekly downtrend, below all EMAs)
Market Cycle:   Broad Bear Channel -> potential W Bottom

Pattern:        LL DB (Lower Low Double Bottom) at $6.40
                Bottom 1: ~$7.60 (Oct), Bottom 2: ~$6.40 (Feb)
                Falling wedge confluence
Probability:    ~60% (Brooks: 75% for LL DB, discounted for weak context)
Signal Quality: 0.6 (no strong bull reversal bar yet)

Direction:      Long (conditional)
Entry Type:     Stop order above bull signal bar
Entry Price:    Wait for daily bull bar closing above $9.20
Stop Loss:      $6.30 (below Bottom 2)
Target 1:       $11.50 (EMA 50, scalp)
Target 2:       $14.80 (EMA 200, swing)
Target 3:       $19-20 (neckline, full W confirmation)
R:R:            1:1 (scalp) / 1:2.8 (swing)

Risk:           1% account
Position Size:  account_size * 0.01 / (entry - stop)

Invalidation:   Daily close below $6.30
Time Stop:      No follow-through within 10 daily bars
```

---

## 4. Future: LLM Synthesis Layer

The ultimate goal is to feed the structured context into an LLM for natural language reasoning:

```
Input to LLM:
  - Market structure analysis (from analyze_structure)
  - Visual pattern matches (from CLIP search)
  - Knowledge base rules (from Brooks/方方土)
  - Key levels and indicators

Output from LLM:
  - Natural language trading plan
  - Reasoning chain: "Because X pattern in Y context, with Z probability..."
  - Risk warnings and caveats
```

This can be done via local LLM (Ollama/vLLM) or API (Claude/GPT) in a future iteration.
