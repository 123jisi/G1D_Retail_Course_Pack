#!/usr/bin/env bash
# Step 03: Clean (exclude dirty episodes), merge multi-task, unify fixed left arm,
# split train/val (zero leakage), and compute 28D norm_stats.json + train_start_pose.json.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash bin/03_prepare_and_norm.sh [--config <course_config.json>] [--output-dir <dir>] [--run-dir <dir>]
EOF
}

out_override=""
run_override=""
while (($#)); do
  case "$1" in
    --config) COURSE_CONFIG="${2:?}"; shift 2 ;;
    --output-dir) out_override="${2:?}"; shift 2 ;;
    --run-dir) run_override="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

course_load_config "$COURSE_CONFIG"
prep_dir="${out_override:-$COURSE_PREPARED_DIR}"
run_dir="${run_override:-$COURSE_RUN_DIR}"
mkdir -p "$prep_dir" "$run_dir"

specs_file="$prep_dir/_input_specs.json"
"$COURSE_INFER_PYTHON" - "$COURSE_CONFIG" "$COURSE_LEROBOT_BASE_DIR" "$specs_file" <<'PY'
import json, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
base_dir = Path(sys.argv[2])
specs = []
for item in cfg.get('data', {}).get('raw_inputs', []):
    d = base_dir / item['name']
    if not (d / 'meta/info.json').is_file():
        sys.exit(f"ERROR: 未找到转换后的数据集 {d}，请先运行 bash bin/01_convert.sh")
    specs.append({
        'name': item['name'],
        'dir': str(d),
        'task_prompt': item.get('task_prompt'),
        'exclude_episodes': item.get('exclude_episodes', []),
    })
Path(sys.argv[3]).write_text(json.dumps(specs, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
PY

cmd=(
  "$COURSE_INFER_PYTHON" -u "$PACK_ROOT/scripts/prepare_and_norm_28d.py"
  --specs-json "$specs_file"
  --output-dir "$prep_dir"
  --also-write-norm-to "$run_dir"
  --val-per-task "$COURSE_VAL_PER_TASK"
  --seed "$COURSE_SPLIT_SEED"
  --left-state-span "$COURSE_LEFT_STATE_SPAN"
  --left-action-span "$COURSE_LEFT_ACTION_SPAN"
)
[[ "$COURSE_FIX_LEFT_ARM" == "1" ]] && cmd+=(--fix-left-arm) || cmd+=(--no-fix-left-arm)
[[ "$COURSE_INCLUDE_CHASSIS_STATE" == "1" ]] && cmd+=(--include-chassis-state) || cmd+=(--no-include-chassis-state)
exec "${cmd[@]}"
