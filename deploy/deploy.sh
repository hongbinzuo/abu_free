#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Abu Free 一键部署脚本
# 用法: sudo bash deploy.sh
# 前提: 代码已经 clone 到 /opt/abu_free
# ============================================================

APP_DIR="/opt/abu_free"
LOG_DIR="${APP_DIR}/logs"
VENV_DIR="${APP_DIR}/.venv"
SERVICE_USER="abu"

echo "=== 1. 安装系统依赖 ==="
apt update
apt install -y python3.11 python3.11-venv python3.11-dev \
    git fonts-wqy-microhei libgl1-mesa-glx libglib2.0-0

echo "=== 2. 创建服务用户 ==="
if ! id "${SERVICE_USER}" &>/dev/null; then
    useradd -r -s /bin/false -d "${APP_DIR}" "${SERVICE_USER}"
fi

echo "=== 3. 创建目录 ==="
mkdir -p "${LOG_DIR}"
mkdir -p "${APP_DIR}/data/db_clean"
mkdir -p "${APP_DIR}/data/knowledge_db"
mkdir -p "${APP_DIR}/data/charts_scan"

echo "=== 4. Python 虚拟环境 ==="
if [ ! -d "${VENV_DIR}" ]; then
    python3.11 -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/pip" install --upgrade pip
"${VENV_DIR}/bin/pip" install -r "${APP_DIR}/requirements.txt"
"${VENV_DIR}/bin/pip" install -e "${APP_DIR}/packages/trade-auditor/"

echo "=== 5. 部署 systemd 文件 ==="
cp "${APP_DIR}/deploy/abu-scan.service"  /etc/systemd/system/
cp "${APP_DIR}/deploy/abu-scan.timer"    /etc/systemd/system/
cp "${APP_DIR}/deploy/abu-audit.service" /etc/systemd/system/
cp "${APP_DIR}/deploy/abu-audit.timer"   /etc/systemd/system/

echo "=== 6. 配置日志轮转 ==="
cat > /etc/logrotate.d/abu-free << 'EOF'
/opt/abu_free/logs/*.log {
    daily
    rotate 14
    compress
    missingok
    notifempty
    copytruncate
}
EOF

echo "=== 7. 设置权限 ==="
chown -R "${SERVICE_USER}:${SERVICE_USER}" "${APP_DIR}"

echo "=== 8. 启用定时器 ==="
systemctl daemon-reload
systemctl enable --now abu-scan.timer
systemctl enable --now abu-audit.timer

echo "=== 9. 验证 ==="
systemctl list-timers abu-*

echo ""
echo "部署完成！"
echo ""
echo "接下来你需要手动做："
echo "  1. 把 FAISS 索引从 Windows 拷贝过来："
echo "     scp -r data/db_clean/ server:${APP_DIR}/data/db_clean/"
echo "     scp -r data/knowledge_db/ server:${APP_DIR}/data/knowledge_db/"
echo "  2. 跑一次健康检查："
echo "     sudo -u ${SERVICE_USER} ${VENV_DIR}/bin/python ${APP_DIR}/src/market_scanner.py --healthcheck"
echo "  3. 手动触发一次测试："
echo "     sudo systemctl start abu-scan.service"
echo "     tail -f ${LOG_DIR}/scan.log"
