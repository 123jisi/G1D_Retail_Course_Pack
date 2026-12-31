#!/usr/bin/env bash
# Step 07: Config-driven G1-D real-robot deployment launcher (zero hardcoding).
# Supports modes: print-config | preflight | server | check | live
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash bin/07_deploy.sh <print-config|preflight|server|check|live> [options] [-- extra_args...]

External CLI options (override course_config.json):
  --config <path>         Path to course_config.json
  --task <name>           Task key in deploy.tasks (e.g. green_tea | cola_return)
  --prompt "<text>"       Explicit task prompt string
  --host <ip>             Policy server host (default: 127.0.0.1)
  --port <port>           Policy server port (default: 29652)
  --checkpoint <path>     'best', 'latest', or explicit LoRA checkpoint path
  --run-dir <path>        Override training run directory (containing norm_stats.json & best.json)
  --lock-chassis          Lock chassis output (for stationary arm-only test)
  --unlock-chassis        Unlock chassis output (normal mobile retail)
  --replace-server        (server mode) Stop existing pi05_deploy.server on target port first
  -h, --help              Show this help
EOF
}

mode=""
replace_server=0
ckpt_override=""
task_override=""
prompt_override=""
host_override=""
port_override=""
run_override=""
chassis_override=""
extra_args=()

while (($#)); do
  case "$1" in
    print-config|preflight|server|check|live)
      if [[ -z "$mode" ]]; then mode="$1"; else extra_args+=("$1"); fi
      shift ;;
    --config) COURSE_CONFIG="${2:?}"; shift 2 ;;
    --task) task_override="${2:?}"; shift 2 ;;
    --prompt) prompt_override="${2:?}"; shift 2 ;;
    --host) host_override="${2:?}"; shift 2 ;;
    --port) port_override="${2:?}"; shift 2 ;;
    --checkpoint) ckpt_override="${2:?}"; shift 2 ;;
    --run-dir) run_override="${2:?}"; shift 2 ;;
    --lock-chassis) chassis_override="1"; shift ;;
    --unlock-chassis) chassis_override="0"; shift ;;
    --replace-server) replace_server=1; shift ;;
    -h|--help|help) usage; exit 0 ;;
    --) shift; extra_args+=("$@"); break ;;
    *) extra_args+=("$1"); shift ;;
  esac
done

[[ -n "$mode" ]] || { usage >&2; exit 2; }
course_load_config "$COURSE_CONFIG"

[[ -n "$run_override" ]] && export PI05_RUN_DIR="$run_override"
[[ -n "$host_override" ]] && export PI05_SERVER_HOST="$host_override"
[[ -n "$port_override" ]] && export PI05_SERVER_PORT="$port_override"
[[ -n "$task_override" ]] && export PI05_TASK_MODE="$task_override"
export PI05_SERVER_URL="ws://${PI05_SERVER_HOST}:${PI05_SERVER_PORT}"

# Resolve task prompt, lock_chassis, and concrete checkpoint path (resolving best/latest against PI05_RUN_DIR!)
eval "$(python3 - "$COURSE_CONFIG" "$PI05_RUN_DIR" "${ckpt_override:-$COURSE_DEPLOY_CKPT}" "$PI05_TASK_MODE" "$prompt_override" "$chassis_override" "$mode" <<'PY'
import json, shlex, sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
run_dir = Path(sys.argv[2])
ckpt_arg = sys.argv[3]
task_mode = sys.argv[4]
prompt_ovr = sys.argv[5]
chassis_ovr = sys.argv[6]
mode = sys.argv[7]

tasks = cfg.get('deploy', {}).get('tasks', {})
task_cfg = tasks.get(task_mode, {})
prompt = prompt_ovr or task_cfg.get('prompt', '')
if not prompt and mode in ('check', 'live'):
    sys.exit(f"ERROR: 未知任务模式 '{task_mode}'（可用: {', '.join(tasks)}），或直接传 --prompt \"<任务文本>\"")

if chassis_ovr in ('0', '1'):
    lock_chassis = chassis_ovr
elif mode == 'server':
    lock_chassis = '0'
else:
    lock_chassis = '1' if bool(task_cfg.get('lock_chassis', False)) else '0'

def resolve_pointer(meta_file: Path, rdir: Path) -> str | None:
    if not meta_file.is_file():
        return None
    meta = json.loads(meta_file.read_text(encoding='utf-8'))
    cands = []
    if meta.get('rel_path'):
        cands.append(rdir / str(meta['rel_path']))
    if meta.get('path'):
        rp = Path(str(meta['path']))
        cands.append(rp)
        if rp.parent.name in ('checkpoints', 'best_weights'):
            cands.append(rdir / rp.parent.name / rp.name)
        elif rp.name == 'pretrained_model' and rp.parent.parent.name in ('checkpoints', 'best_weights'):
            cands.append(rdir / rp.parent.parent.name / rp.parent.name)
    if meta.get('step') is not None:
        sd = f"{int(meta['step']):06d}"
        cands.extend([rdir / 'checkpoints' / sd, rdir / 'best_weights' / sd])
    for c in cands:
        for w in (c / 'pretrained_model/adapter_model.safetensors', c / 'adapter_model.safetensors'):
            if w.is_file():
                return str(w.resolve())
        if c.exists():
            return str(c.resolve())
    return None

ckpt_resolved = ckpt_arg
if ckpt_arg == 'best':
    ckpt_resolved = resolve_pointer(run_dir / 'best.json', run_dir) or ckpt_arg
elif ckpt_arg == 'latest':
    ckpt_resolved = resolve_pointer(run_dir / 'checkpoints/latest.json', run_dir) or ckpt_arg

print(f"export PI05_TASK_PROMPT={shlex.quote(prompt)}")
print(f"export PI05_LOCK_CHASSIS={shlex.quote(lock_chassis)}")
print(f"export PI05_EXPECTED_CHECKPOINT={shlex.quote(ckpt_resolved)}")
PY
)"

export PYTHONPATH="$PACK_ROOT/deploy${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$PI05_RUNTIME_ROOT"

if [[ "$mode" == "print-config" ]]; then
  cat <<EOF
COURSE_CONFIG=$COURSE_CONFIG
PI05_RUN_DIR=$PI05_RUN_DIR
PI05_EXPECTED_CHECKPOINT=$PI05_EXPECTED_CHECKPOINT
PI05_BASE_MODEL_DIR=$PI05_BASE_MODEL_DIR
PI05_HOME_POSE_FILE=$PI05_HOME_POSE_FILE
PI05_RUNTIME_ROOT=$PI05_RUNTIME_ROOT
PI05_STATISTICS_SOURCE=$PI05_STATISTICS_SOURCE
PI05_TASK_MODE=$PI05_TASK_MODE
PI05_TASK_PROMPT=$PI05_TASK_PROMPT
PI05_SERVER_HOST=$PI05_SERVER_HOST
PI05_SERVER_PORT=$PI05_SERVER_PORT
PI05_SERVER_URL=$PI05_SERVER_URL
PI05_LOCK_LEFT_ARM=$PI05_LOCK_LEFT_ARM
PI05_LOCK_LEFT_HAND=$PI05_LOCK_LEFT_HAND
PI05_LOCK_CHASSIS=$PI05_LOCK_CHASSIS
PI05_SWAP_WRIST_CAMERAS=$PI05_SWAP_WRIST_CAMERAS
PI05_NETWORK_INTERFACE=$PI05_NETWORK_INTERFACE
PI05_IMAGE_HOST=$PI05_IMAGE_HOST
PI05_MOBILE_SSH_HOST=$PI05_MOBILE_SSH_HOST
PI05_PYTHON=$PI05_PYTHON
PI05_CONTROL_PYTHON=$PI05_CONTROL_PYTHON
EOF
  exit 0
fi

require_filled_path "paths.base_model_dir" "$PI05_BASE_MODEL_DIR"
require_filled_path "paths.control_python" "$PI05_CONTROL_PYTHON"
control_lib="$(dirname -- "$PI05_CONTROL_PYTHON")/../lib"
export LD_LIBRARY_PATH="$control_lib:$CYCLONEDDS_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd "$PACK_ROOT/deploy"
case "$mode" in
  preflight)
    exec "$PI05_PYTHON" -B -m pi05_deploy.live_preflight --three-camera "${extra_args[@]}"
    ;;
  server)
    if python3 - "$PI05_SERVER_HOST" "$PI05_SERVER_PORT" <<'PY'
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.bind((sys.argv[1], int(sys.argv[2])))
    sys.exit(1)
except OSError:
    sys.exit(0)
finally:
    s.close()
PY
    then
      if [[ "$replace_server" == "1" ]]; then
        pids="$(pgrep -f "[p]i05_deploy\.server.*--port ${PI05_SERVER_PORT}\b" || true)"
        [[ -n "$pids" ]] && { kill $pids || true; sleep 1; }
      else
        echo "ERROR: ${PI05_SERVER_HOST}:${PI05_SERVER_PORT} 已被占用，请改用 --port <新端口> 或加 --replace-server。" >&2
        exit 1
      fi
    fi
    srv_args=(
      --checkpoint "$PI05_EXPECTED_CHECKPOINT"
      --base-model "$PI05_BASE_MODEL_DIR"
      --host "$PI05_SERVER_HOST"
      --port "$PI05_SERVER_PORT"
      --device "$PI05_DEVICE"
      --execution-horizon "$PI05_EXECUTION_HORIZON"
      --rtc-guidance "$PI05_RTC_GUIDANCE"
      --rtc-schedule "$PI05_RTC_SCHEDULE"
      --chunk-smooth-passes "$PI05_CHUNK_SMOOTH_PASSES"
      --three-camera
    )
    [[ "$PI05_RTC" == "1" ]] && srv_args+=(--rtc) || srv_args+=(--no-rtc)
    [[ "$PI05_SWAP_WRIST_CAMERAS" == "1" ]] && srv_args+=(--swap-wrist-cameras) || srv_args+=(--no-swap-wrist-cameras)
    [[ "$PI05_LOCK_LEFT_ARM" == "1" ]] && srv_args+=(--lock-left-arm) || srv_args+=(--unlock-left-arm)
    [[ "$PI05_LOCK_LEFT_HAND" == "1" ]] && srv_args+=(--lock-left-hand) || srv_args+=(--unlock-left-hand)
    [[ "$PI05_LOCK_CHASSIS" == "1" ]] && srv_args+=(--lock-chassis) || srv_args+=(--unlock-chassis)
    exec "$PI05_PYTHON" -B -m pi05_deploy.server "${srv_args[@]}" "${extra_args[@]}"
    ;;
  check|live)
    "$PI05_PYTHON" -B -m pi05_deploy.live_preflight --three-camera
    cli_args=(
      --network-interface "$PI05_NETWORK_INTERFACE"
      --image-host "$PI05_IMAGE_HOST"
      --server "$PI05_SERVER_URL"
      --task "$PI05_TASK_PROMPT"
      --three-camera
      --smoothing te-damped
      --output-envelope on
      --arm-max-velocity "$PI05_ARM_MAX_VELOCITY"
      --arm-max-accel "$PI05_ARM_MAX_ACCEL"
      --envelope-gain "$PI05_ENVELOPE_GAIN"
      --target-ema "$PI05_TARGET_EMA"
      --te-age-decay "$PI05_TE_AGE_DECAY"
      --te-arrival-ramp "$PI05_TE_ARRIVAL_RAMP"
      --te-expiration-ramp "$PI05_TE_EXPIRATION_RAMP"
    )
    [[ "$PI05_LOCK_LEFT_ARM" == "1" ]] && cli_args+=(--lock-left-arm) || cli_args+=(--unlock-left-arm)
    [[ "$PI05_LOCK_CHASSIS" == "1" ]] && cli_args+=(--lock-chassis) || cli_args+=(--unlock-chassis)
    if [[ "$PI05_HOME_TO_TRAIN_START" == "1" ]]; then
      cli_args+=(--home-to-train-start --home-max-speed "$PI05_HOME_MAX_SPEED" --home-pose-file "$PI05_HOME_POSE_FILE")
    fi
    if [[ "$mode" == "check" ]]; then
      cli_args=(--check-only --check-model --record-rgb "${cli_args[@]}")
    fi
    exec "$PI05_PYTHON" -B -m pi05_deploy.client "${cli_args[@]}" "${extra_args[@]}"
    ;;
esac
