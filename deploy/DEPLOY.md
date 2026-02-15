# Abu Free 服务器部署指南

## 概述

在 Linux VPS 上部署交易信号系统，实现：
- 随机时间自动扫描生成交易计划（每天 2 次，时间完全随机）
- T+1 自动评估历史信号（每天 1 次）
- 资源隔离，不影响 VPS 上已有的 web 服务

## 系统要求

- Ubuntu 22.04+ / Debian 12+
- 内存 4GB+（CLIP 模型 + FAISS 约占 2GB）
- 磁盘 5GB+（模型缓存 + 数据库）
- Python 3.11+

## 文件结构

```
deploy/
├── deploy.sh              # 一键部署脚本
├── abu-scan.service       # 扫描服务（oneshot）
├── abu-scan.timer         # 扫描定时器（随机触发）
├── abu-audit.service      # T+1 评估服务（oneshot）
└── abu-audit.timer        # 评估定时器（每天一次）
```

## 部署步骤

### 1. 把代码弄到服务器上

```bash
cd /opt
git clone <你的repo地址> abu_free
cd abu_free
```

### 2. 拷贝 FAISS 索引（必须）

这些文件不在 git 里，需要从 Windows 手动传：

```bash
# 在 Windows 上执行（把 server 换成你的 VPS 地址）
scp -r data/db_clean/ server:/opt/abu_free/data/db_clean/
scp -r data/knowledge_db/ server:/opt/abu_free/data/knowledge_db/

# 可选：图片参考（报告里用的）
scp -r data/images/ server:/opt/abu_free/data/images/
scp -r data/notes/ server:/opt/abu_free/data/notes/
```

关键文件：
- `data/db_clean/index.faiss` + `index_meta.json` — CLIP 视觉索引
- `data/knowledge_db/knowledge.faiss` + `knowledge_meta.json` — 知识库索引

没有这两个，扫描会报错。

### 3. 运行部署脚本

```bash
sudo bash deploy/deploy.sh
```

脚本会自动完成：安装系统依赖、创建服务用户、配置 Python 虚拟环境、部署 systemd 定时器、配置日志轮转。

### 4. 健康检查

```bash
sudo -u abu /opt/abu_free/.venv/bin/python /opt/abu_free/src/market_scanner.py --healthcheck
```

5 项检查全过就 OK。首次运行会下载 CLIP 和 MiniLM 模型（约 500MB），需要联网。

### 5. 手动测试一次

```bash
# 触发一次扫描
sudo systemctl start abu-scan.service
tail -f /opt/abu_free/logs/scan.log

# 触发一次评估
sudo systemctl start abu-audit.service
tail -f /opt/abu_free/logs/audit.log
```

## 调度策略

### 扫描（abu-scan.timer）

```
OnCalendar=*-*-* 00:00:00
OnCalendar=*-*-* 12:00:00
RandomizedDelaySec=43200
```

每天有 2 个触发点（00:00 和 12:00），每个加 0~12 小时的随机延迟。实际执行时间均匀分布在 24 小时内，完全不可预测。

### 评估（abu-audit.timer）

```
OnCalendar=*-*-* 02:00:00
RandomizedDelaySec=28800
```

每天 02:00 触发，加 0~8 小时随机延迟，实际在 02:00~10:00 之间随机执行。自动评估所有 PENDING 状态的计划。

## 对 web 服务的影响

两个 service 都配了资源限制，不会抢占你的 web 服务：

| 限制项 | 扫描服务 | 评估服务 |
|--------|---------|---------|
| 内存硬上限 | 2GB | 1GB |
| 内存软上限 | 1.5GB | 768MB |
| CPU 配额 | 80% | 50% |
| 进程优先级 | Nice=10（低优先级） | Nice=10 |
| IO 调度 | idle（空闲时才用） | idle |

- `Nice=10` — 进程优先级低于默认值，web 服务优先获得 CPU
- `IOSchedulingClass=idle` — 只在磁盘空闲时才做 IO，不影响 web 的磁盘读写
- `MemoryMax` — 超过硬上限直接被 kill，不会把整机内存吃光
- `Conflicts=abu-scan.service` — 评估和扫描不会同时运行，避免 DuckDB 锁冲突

如果你的 VPS 内存只有 2GB，建议把扫描的 `MemoryMax` 改成 `1536M`。

## 日常运维

```bash
# 查看定时器状态和下次触发时间
systemctl list-timers abu-*

# 查看最近一次扫描日志
journalctl -u abu-scan.service -n 50

# 查看最近一次评估日志
journalctl -u abu-audit.service -n 50

# 实时看日志文件
tail -f /opt/abu_free/logs/scan.log
tail -f /opt/abu_free/logs/audit.log

# 临时停止定时器
sudo systemctl stop abu-scan.timer
sudo systemctl stop abu-audit.timer

# 重新启用
sudo systemctl start abu-scan.timer
sudo systemctl start abu-audit.timer
```

## 更新代码

```bash
cd /opt/abu_free
sudo -u abu git pull
# 如果依赖有变化
sudo -u abu .venv/bin/pip install -r requirements.txt
# 如果 systemd 文件有变化
sudo cp deploy/abu-*.service deploy/abu-*.timer /etc/systemd/system/
sudo systemctl daemon-reload
```

## 配置调整

编辑 `/opt/abu_free/.env`（可选）：

```bash
ACCOUNT_SIZE=10000
DEFAULT_RISK_PCT=0.01
MIN_PLAN_SCORE=0.3
```

修改后不需要重启任何服务，下次定时触发时自动生效。

## 故障排查

| 问题 | 排查 |
|------|------|
| 扫描报 RuntimeError | 检查 FAISS 索引文件是否拷贝到位 |
| 评估全部 missing price data | 旧格式计划，需要跑迁移脚本修复 |
| 内存不足被 kill | `journalctl -u abu-scan.service` 看 OOM，调低 MemoryMax |
| DuckDB 锁错误 | 扫描和评估同时跑了，Conflicts 配置应该能防止，检查 timer |
| 模型下载失败 | 首次运行需要联网下载 ~500MB 模型到 ~/.cache/huggingface/ |
