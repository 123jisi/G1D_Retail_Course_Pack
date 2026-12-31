#!/usr/bin/env bash
# Step 06: Offline open-loop evaluation on validation set (action_send=0).
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash bin/06_eval_openloop.sh [--config <course_config.json>] [--checkpoint best|latest|<path>] [--output-dir <dir>] [--device cuda|cpu]

Safety reminder:
  Run only when GPU training is stopped/finished to avoid VRAM contention.
EOF
}

ckpt_override=""
out_override=""
dev_override=""
while (($#)); do
  case "$1" in
    --config) COURSE_CONFIG="${2:?}"; shift 2 ;;
    --checkpoint) ckpt_override="${2:?}"; shift 2 ;;
    --output-dir) out_override="${2:?}"; shift 2 ;;
    --device) dev_override="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

course_load_config "$COURSE_CONFIG"
require_filled_path "paths.base_model_dir" "$PI05_BASE_MODEL_DIR"
ckpt="${ckpt_override:-$COURSE_EVAL_CKPT}"
out_dir="${out_override:-$COURSE_EVAL_OUT_DIR}"
device="${dev_override:-$PI05_DEVICE}"

exec "$COURSE_INFER_PYTHON" -u "$PACK_ROOT/scripts/eval_openloop.py" \
  --base-model "$PI05_BASE_MODEL_DIR" \
  --run-dir "$COURSE_RUN_DIR" \
  --checkpoint "$ckpt" \
  --val-dir "$COURSE_PREPARED_DIR/val" \
  --output-dir "$out_dir" \
  --exec-horizon "$COURSE_EVAL_EXEC_HORIZON" \
  --chunk-size "$COURSE_EVAL_CHUNK_SIZE" \
  --device "$device"
