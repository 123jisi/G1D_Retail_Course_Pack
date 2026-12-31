#!/usr/bin/env bash
# Sync clean Pi0.5 onboard chassis feedback/control helper to G1-D PC2 over passwordless SSH.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROBOT_HOST="${1:-g1}"
REMOTE_DIR="${2:-/home/unitree/g1d_pi05_onboard}"

echo "==> 检查 SSH 免密连通性 (${ROBOT_HOST})..."
ssh -o BatchMode=yes -o ConnectTimeout=5 "$ROBOT_HOST" "mkdir -p '$REMOTE_DIR'"

echo "==> 同步 g1d_chassis_worker.py -> ${ROBOT_HOST}:${REMOTE_DIR}/"
scp -o BatchMode=yes "$SCRIPT_DIR/g1d_chassis_worker.py" "${ROBOT_HOST}:${REMOTE_DIR}/g1d_chassis_worker.py"

echo "==> 校验机载端文件与服务状态（只读，action_send=0）..."
ssh -o BatchMode=yes "$ROBOT_HOST" "
  chmod +x '${REMOTE_DIR}/g1d_chassis_worker.py'
  ls -lh '${REMOTE_DIR}/g1d_chassis_worker.py'
  echo '--- Onboard services ---'
  systemctl is-active brainco_hand.service teleimager.service || true
  pgrep -af slamware_ros_sdk_server_node | head -n 3 || echo 'slamware_ros_sdk_server_node not found'
"
echo "==> 同步完成！请确认 config/course_config.json 中 deploy.mobile_remote_cmd 为："
echo "    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/unitree/miniconda3/envs/tv/bin/python -u ${REMOTE_DIR}/g1d_chassis_worker.py"
