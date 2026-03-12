# US500 5分钟价格行为策略研究落地说明

## 1. 先说结论

这份策略可以被量化和回测，但不能直接把文档里的“73% / 81% / 90%+”当作可信先验。落地时必须把它拆成：

1. 可观测特征：突破强度、回调长度、第二波、微通道、均线距离、时间窗口、成交量。
2. 明确事件：什么时候产生信号，什么时候触发入场，止损放哪里，多久没走出来就算失败。
3. 统一评估口径：胜率、期望值、利润因子、最大回撤、按 setup/hour/regime 的分组表现。

当前仓库已有逐K线成交模拟器，但 `DuckDB` 里暂时没有 `US500` 的 `5m` 历史数据，所以现阶段最正确的做法不是“先跑结论”，而是“先定义协议，再接数据做验证”。

## 2. 这份策略里哪些内容能量化

### 2.1 可以直接量化的部分

- 强突破
  - `body_ratio > 0.5`
  - 多头收盘在K线前25%，空头收盘在后25%
  - 高/低点相对前一根K线至少突破 `1 tick`
- 第二波
  - 过去 `N` 根K线中已经出现过同方向强突破
  - 当前信号前有 `3-4` 根反向回调
  - 回调未破第一波起点
- 微通道
  - 多头为连续更高低点
  - 空头为连续更低高点
  - doji 占比、实体占比可以当作强弱评分
- 时间过滤
  - 美东 `10:10` 之前禁止入场
  - 午盘、尾盘分组单独统计
- 远离均线
  - 用 `EMA20` 或 `VWAP` 的 tick 距离近似
- 成交量放大
  - 当前量 / 过去 `20` 根均量

### 2.2 不能直接相信、需要重新定义的部分

- “支撑/阻力附近”
  - 文本定义不够精确，必须决定是用滚动 swing high/low、前高前低、VWAP、开盘价，还是人工标注。
- “新闻K”
  - 纯 OHLCV 无法可靠识别，需要外部事件数据，或者单独把超大 range bar 当 proxy。
- “Leg 3-4 末段行情”
  - 文本里很关键，但如果不定义 leg 计数规则，回测会失真。
- “IMM FT”
  - 需要明确成“突破后的下一根K线是否同向收盘/创新高(低)”。

## 3. 推荐的评估框架

### 3.1 最小可行评估

先只评估一个最干净的子策略：

- 市场：`US500`
- 周期：`5m`
- 信号：`强突破 + 3-4根回调 + 10:10后 + 靠近EMA`
- 入场：信号K高点/低点外 `1 tick` stop entry
- 止损：信号K另一端外 `1 tick`
- 止盈：固定 `1.5R`
- 超时：`12` 根K线

先把这个子策略跑通，再逐步叠加：

1. 第二波过滤
2. 微通道过滤
3. 成交量过滤
4. 支撑/阻力过滤
5. 午盘禁做/降权

### 3.2 结果指标

至少看这几项：

- `win_rate`
- `avg_pnl_r`
- `profit_factor`
- `max_drawdown_r`
- `expectancy_r = win_rate * avg_win_r + loss_rate * avg_loss_r`
- `trades`

必须按下面维度切分：

- `setup`: breakout / second_leg / micro_channel
- `hour_et`: 10点、11点、12点、14点、15点
- `direction`: long / short
- `quality_bucket`: 高质量 / 中质量 / 低质量

### 3.3 避免“伪胜率”

这份策略最容易掉进三个坑：

1. 只看胜率，不看 `R`
2. 样本太少，几个交易就得出“80%胜率”
3. 一边调参一边回看同一段历史，产生过拟合

建议至少做：

- 训练 / 验证 / 留出测试 三段切分
- 按周或按月 walk-forward
- 参数只允许小范围调节
- 每次只改一层过滤，不同时改入场、止损、时间窗

## 4. 实现建议

### 4.1 代码结构

仓库中已新增：

- `src/us500_price_action.py`
  - 特征提取
  - 信号生成
  - 回测执行
  - 汇总统计
- `scripts/run_us500_price_action_backtest.py`
  - 支持 CSV 或 DuckDB 直接跑

### 4.2 目前实现的量化规则

当前版本已经支持：

- 强突破识别
- 回调计数
- 第二波近似识别
- 微通道强度评分
- 10:10 之后才允许入场
- 靠近 EMA / 靠近滚动支撑阻力过滤
- 固定 `R` 止盈 + 时间止损
- 按 setup / hour 分组统计

### 4.3 明确还没有编码的部分

以下内容还只是“研究待补项”：

- 更可靠的 leg 计数
- 新闻事件过滤
- 更真实的支撑阻力定义
- 分批止盈
- 同一时间多信号冲突的组合管理
- 交易成本的真实校准

## 5. 数据要求

想让回测结果有参考价值，至少要有：

- `US500 5m` 连续历史K线
- `timestamp, open, high, low, close, volume`
- 时区可确认
- 最好覆盖 6 个月以上

当前库里没有这份数据，所以现在能做的是“把框架搭好”，不能假装已经验证了策略。

## 6. 运行方式

### 6.0 先导入 Gate.io 的 US500 5m 数据

```powershell
python scripts/import_gateio_index_history.py `
  --preset us500 `
  --timeframe 5m `
  --lookback-days 180
```

默认会把 Gate 的 `SPX500/USDT:USDT` 以 `US500` 的名字写入 DuckDB。
如果请求超出 Gate 的最近K线窗口，脚本会自动截断到交易所允许的最大范围。

### 6.0.1 每小时只推送 US500 到独立 Discord 频道

在 `.env` 里单独配置：

```env
DISCORD_US500_WEBHOOK_URL=https://discord.com/api/webhooks/...
# DISCORD_US500_MENTION=@here
```

运行一次：

```powershell
python scripts/run_us500_hourly_signal.py --post
```

Windows 定时任务可以直接调用：

```cmd
scripts\windows\run_us500_hourly_signal.cmd
```

这个脚本只处理 `US500`，不会发其他品种；并且会用 `data/us500_hourly_signal_state.json` 做去重，避免同一信号重复推送。

### 6.1 CSV

```powershell
python scripts/run_us500_price_action_backtest.py `
  --csv C:\path\to\us500_5m.csv `
  --source-timezone America/New_York `
  --tick-size 0.25 `
  --target-r 1.5 `
  --export-signals docs\us500_signals.csv `
  --export-trades docs\us500_trades.csv
```

如果 CSV 里的时间戳本来就是 UTC，就把 `--source-timezone` 改成 `UTC`。

### 6.2 DuckDB

```powershell
python scripts/run_us500_price_action_backtest.py `
  --duckdb-symbol US500 `
  --timeframe 5m `
  --source-timezone UTC `
  --tick-size 0.25
```

## 7. 最推荐的研究顺序

1. 先确认 `Gate.io TRADFi` 的 `US500` tick size 和时间戳时区。
2. 导入至少 6 个月 `5m` 历史数据。
3. 先只跑 `breakout + pullback + 10:10 filter` 基线版本。
4. 再比较：
   - 加第二波过滤是否提升 `avg_pnl_r`
   - 加微通道过滤是否减少样本但提升质量
   - 加成交量过滤是否提升稳定性
5. 最后再讨论优化止盈止损，而不是先拿“胜率>50%”当目标。

## 8. 对原策略文本的判断

这份策略文本适合作为“研究假设”，不适合作为“直接实盘规则”。最大原因不是理念错，而是：

- 规则名词很多，但边界不够严格
- 一些胜率数字像经验值，不像已复现统计
- 多个条件之间可能高度共线，叠加后样本会很少

所以正确姿势是：

把它当成一个可分层验证的 alpha 假设集合，而不是单一确定性圣杯。
