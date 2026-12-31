#!/usr/bin/env bash
# Step 01: Convert raw Unitree recordings OR standardize LeRobot v2.1 dir/.zip -> LeRobot v2.1.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash bin/01_convert.sh [--config <course_config.json>] [--input <path> --output <dir> [--task-prompt "<text>"]] [--fps 30]

If --input is omitted, converts every entry in config.data.raw_inputs into <lerobot_base_dir>/<name>.
EOF
}

inp=""
out=""
prompt=""
fps_override=""
while (($#)); do
  case "$1" in
    --config) COURSE_CONFIG="${2:?}"; shift 2 ;;
    --input) inp="${2:?}"; shift 2 ;;
    --output|--output-dir) out="${2:?}"; shift 2 ;;
    --task-prompt) prompt="${2:?}"; shift 2 ;;
    --fps) fps_override="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

course_load_config "$COURSE_CONFIG"
fps="${fps_override:-$COURSE_FPS}"

if [[ -n "$inp" ]]; then
  [[ -n "$out" ]] || { echo "ERROR: 指定 --input 时需同时指定 --output <目录>" >&2; exit 2; }
  cmd=("$COURSE_INFER_PYTHON" -u "$PACK_ROOT/scripts/convert_to_lerobot.py" --input "$inp" --output-dir "$out" --fps "$fps")
  [[ -n "$prompt" ]] && cmd+=(--task-prompt "$prompt")
  exec "${cmd[@]}"
fi

mkdir -p "$COURSE_LEROBOT_BASE_DIR"
"$COURSE_INFER_PYTHON" - "$COURSE_CONFIG" "$COURSE_LEROBOT_BASE_DIR" "$PACK_ROOT/scripts/convert_to_lerobot.py" "$fps" <<'PY'
import json, subprocess, sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
base_out, script, fps = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
inputs = cfg.get('data', {}).get('raw_inputs', [])
if not inputs:
    sys.exit("ERROR: config.data.raw_inputs 为空，请填写数据路径或传入 --input / --output")
for item in inputs:
    src = item['path']
    if not src or src.startswith('<'):
        sys.exit(f"ERROR: data.raw_inputs[{item.get('name')}] 的 path 尚未填写: {src}")
    dst = base_out / item['name']
    cmd = [sys.executable, '-u', script, '--input', src, '--output-dir', str(dst), '--fps', str(fps)]
    if item.get('task_prompt'):
        cmd += ['--task-prompt', item['task_prompt']]
    print(f"==> Converting {item['name']}: {src} -> {dst}", flush=True)
    subprocess.run(cmd, check=True)
PY
