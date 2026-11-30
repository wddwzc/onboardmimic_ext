#!/usr/bin/env bash
# 用仓库根目录 .venv_camera 启动 RealSense UDP -> ZMQ 转发。
# 用法:
#   ./run_realsense_reciever.sh                  # 机器人地址取 host_config 的 g1_new
#   ./run_realsense_reciever.sh 192.168.123.164  # 指定 G1 地址
#   ./run_realsense_reciever.sh --robot-host 192.168.123.164 --fps 30
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PY="$REPO_ROOT/.venv_camera/bin/python"
TARGET="$SCRIPT_DIR/run_realsense_reciever.py"

# exec "$PY" -u "$TARGET" --robot-host 192.168.0.233
exec "$PY" -u "$TARGET" --robot-host 192.168.0.233 --show_ego_view

