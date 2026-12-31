#!/usr/bin/env bash
# Step 02: Automated anomaly & quality audit (duplicates, frozen videos, grasp diversity, chassis vx health).
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash bin/02_audit.sh [--config <course_config.json>] [--dataset <lerobot_dir>] [--report <json_path>] [--no-freeze-check]

If --dataset is omitted, audits every converted subdirectory under config.data.lerobot_base_dir.
EOF
}

ds=""
rep=""
extra=()
while (($#)); do
  case "$1" in
    --config) COURSE_CONFIG="${2:?}"; shift 2 ;;
    --dataset) ds="${2:?}"; shift 2 ;;
    --report) rep="${2:?}"; shift 2 ;;
    --no-freeze-check) extra+=(--no-freeze-check); shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

course_load_config "$COURSE_CONFIG"
mkdir -p "$COURSE_AUDIT_DIR"

if [[ -n "$ds" ]]; then
  rep="${rep:-$COURSE_AUDIT_DIR/audit_$(basename -- "$ds").json}"
  exec "$COURSE_INFER_PYTHON" -u "$PACK_ROOT/scripts/audit_dataset.py" --dataset "$ds" --report "$rep" "${extra[@]}"
fi

found=0
for d in "$COURSE_LEROBOT_BASE_DIR"/*; do
  if [[ -f "$d/meta/info.json" ]]; then
    found=1
    name="$(basename -- "$d")"
    echo "==> Auditing $name ($d)..."
    "$COURSE_INFER_PYTHON" -u "$PACK_ROOT/scripts/audit_dataset.py" \
      --dataset "$d" \
      --report "$COURSE_AUDIT_DIR/audit_${name}.json" \
      "${extra[@]}"
  fi
done
if [[ "$found" == "0" ]]; then
  echo "ERROR: $COURSE_LEROBOT_BASE_DIR 下未找到 LeRobot v2.1 数据集；请先运行 01_convert.sh 或指定 --dataset <目录>。" >&2
  exit 2
fi
