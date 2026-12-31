#!/usr/bin/env bash
# Step 05: Sync JSONL metrics to TensorBoard and launch browser viewer.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash bin/05_tensorboard.sh [--config <course_config.json>] [--run-dir <dir>] [--port 6007]
EOF
}

run_override=""
port_override=""
while (($#)); do
  case "$1" in
    --config) COURSE_CONFIG="${2:?}"; shift 2 ;;
    --run-dir) run_override="${2:?}"; shift 2 ;;
    --port) port_override="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

course_load_config "$COURSE_CONFIG"
run_dir="${run_override:-$COURSE_RUN_DIR}"
port="${port_override:-$COURSE_TB_PORT}"
mkdir -p "$run_dir/tb_logs"

"$COURSE_INFER_PYTHON" -u "$PACK_ROOT/scripts/tb_sync.py" --run-dir "$run_dir" --interval 3 &
SYNC_PID=$!
trap 'kill "$SYNC_PID" 2>/dev/null || true' EXIT

echo "TensorBoard 启动中: http://127.0.0.1:${port} （远程访问请加 SSH 端口转发 -L ${port}:127.0.0.1:${port}）"
exec "$COURSE_INFER_PYTHON" -m tensorboard.main \
  --logdir "$run_dir/tb_logs" \
  --host 127.0.0.1 \
  --port "$port" \
  --reload_interval 3
