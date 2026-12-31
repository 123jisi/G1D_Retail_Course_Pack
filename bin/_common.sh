#!/usr/bin/env bash
# Shared config loader for G1D_Retail_Course_Pack (zero hardcoded paths).
set -euo pipefail

PACK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PACK_ROOT
export COURSE_CONFIG="${COURSE_CONFIG:-$PACK_ROOT/config/course_config.json}"

# Prevent local WebSocket from being hijacked by shell proxies.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

export LEROBOT_SRC="${LEROBOT_SRC:-$PACK_ROOT/deploy/third_party/lerobot/src}"
export PI05_ADAPTER_ROOT="${PI05_ADAPTER_ROOT:-$PACK_ROOT/deploy/robot_adapter}"
export PI05_NATIVE_SNAPSHOT="${PI05_NATIVE_SNAPSHOT:-$PACK_ROOT/deploy/native_snapshot}"
export PI05_ROBOT_URDF="${PI05_ROBOT_URDF:-$PACK_ROOT/deploy/assets/g1_d.urdf}"
export PI05_TRAINING_URDF="${PI05_TRAINING_URDF:-$PACK_ROOT/deploy/assets/training_g1.urdf}"
export PI05_CONTROL_EXTRA="${PI05_CONTROL_EXTRA:-$PACK_ROOT/deploy/robot_adapter/third_party/unitree_sdk2_python}"
export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-$PACK_ROOT/deploy/dependencies/cyclonedds-0.10.2}"

course_load_config() {
  local cfg_file="${1:-$COURSE_CONFIG}"
  if [[ ! -f "$cfg_file" ]]; then
    echo "ERROR: 找不到配置文件: $cfg_file" >&2
    echo "请先复制模板并填好本机路径: cp $PACK_ROOT/config/course_config.example.json $cfg_file" >&2
    exit 2
  fi
  eval "$(python3 - "$cfg_file" "$PACK_ROOT" <<'PY'
import json, os, shlex, subprocess, sys
from pathlib import Path

cfg_path, root_str = Path(sys.argv[1]).resolve(), sys.argv[2]
root = Path(root_str)
cfg = json.loads(cfg_path.read_text(encoding='utf-8'))

paths = cfg.get('paths', {})
work_root_raw = paths.get('work_root', './work')
work_root = str((root / work_root_raw).resolve()) if not Path(work_root_raw).is_absolute() else work_root_raw

def expand(val):
    if not isinstance(val, str):
        return val
    v = val.replace('${work_root}', work_root)
    if v.startswith('./'):
        v = str((root / v).resolve())
    return v

def bstr(v):
    return '1' if bool(v) else '0'

infer_py = expand(paths.get('infer_python', ''))
if not infer_py or infer_py.startswith('<') or not os.access(infer_py, os.X_OK):
    infer_py = sys.executable

ctrl_py = expand(paths.get('control_python', ''))
data = cfg.get('data', {})
tr = cfg.get('train', {})
ev = cfg.get('eval', {})
dep = cfg.get('deploy', {})
ctl = dep.get('control', {})

img_host = os.environ.get('PI05_IMAGE_HOST') or str(dep.get('robot_image_host', '192.168.123.164'))
iface = os.environ.get('PI05_NETWORK_INTERFACE') or dep.get('network_interface', 'auto')
if iface == 'auto':
    parts = img_host.strip().split('.')
    prefix = '.'.join(parts[:3]) + '.' if len(parts) == 4 and all(p.isdigit() for p in parts) else '192.168.123.'
    detected = None
    try:
        out = subprocess.check_output(['ip', '-o', '-4', 'addr', 'show'], text=True, timeout=2)
        for line in out.splitlines():
            cols = line.split()
            if len(cols) >= 4 and cols[1] != 'lo' and cols[3].startswith(prefix):
                detected = cols[1]
                break
    except Exception:
        pass
    if not detected:
        for cand in ('enp4s0', 'eno1'):
            if Path(f'/sys/class/net/{cand}').exists():
                detected = cand
                break
    if not detected and Path('/sys/class/net').is_dir():
        for p in sorted(Path('/sys/class/net').iterdir()):
            if p.name != 'lo' and p.name.startswith(('en', 'eth')):
                detected = p.name
                break
    iface = detected or 'eno1'

exports = {
    'COURSE_CONFIG': str(cfg_path),
    'COURSE_WORK_ROOT': work_root,
    'PI05_BASE_MODEL_DIR': os.environ.get('PI05_BASE_MODEL_DIR') or expand(paths.get('base_model_dir', '')),
    'COURSE_INFER_PYTHON': os.environ.get('COURSE_INFER_PYTHON') or infer_py,
    'PI05_PYTHON': os.environ.get('PI05_PYTHON') or infer_py,
    'PI05_CONTROL_PYTHON': os.environ.get('PI05_CONTROL_PYTHON') or ctrl_py,
    'COURSE_FPS': str(data.get('fps', 30)),
    'COURSE_LEROBOT_BASE_DIR': expand(data.get('lerobot_base_dir', '${work_root}/01_lerobot_base')),
    'COURSE_AUDIT_DIR': expand(data.get('audit_report_dir', '${work_root}/02_audit_report')),
    'COURSE_PREPARED_DIR': expand(data.get('prepared_dir', '${work_root}/03_prepared_28d')),
    'COURSE_VAL_PER_TASK': str(data.get('val_episodes_per_task', 3)),
    'COURSE_SPLIT_SEED': str(data.get('split_seed', 42)),
    'COURSE_FIX_LEFT_ARM': bstr(data.get('fix_left_arm', True)),
    'COURSE_LEFT_STATE_SPAN': str(data.get('left_arm_state_min_span', 0.10)),
    'COURSE_LEFT_ACTION_SPAN': str(data.get('left_arm_action_min_span', 0.01)),
    'COURSE_INCLUDE_CHASSIS_STATE': bstr(data.get('include_chassis_state', True)),
    'COURSE_RUN_DIR': expand(tr.get('run_dir', '${work_root}/04_train_exports28d')),
    'PI05_RUN_DIR': os.environ.get('PI05_RUN_DIR') or expand(tr.get('run_dir', '${work_root}/04_train_exports28d')),
    'COURSE_DATASET_ID': str(tr.get('dataset_id', 'course/g1d_retail_dual_task_28d')),
    'COURSE_TRAIN_STEPS': str(tr.get('steps', 15300)),
    'COURSE_BATCH_SIZE': str(tr.get('batch_size', 8)),
    'COURSE_GRAD_ACCUM': str(tr.get('grad_accum', 1)),
    'COURSE_LORA_RANK': str(tr.get('lora_rank', 16)),
    'COURSE_LORA_ALPHA': str(tr.get('lora_alpha', 16.0)),
    'COURSE_LR': str(tr.get('lr', 2.5e-5)),
    'COURSE_WARMUP_STEPS': str(tr.get('warmup_steps', 500)),
    'COURSE_WEIGHT_DECAY': str(tr.get('weight_decay', 1e-10)),
    'COURSE_EVAL_EVERY': str(tr.get('eval_every', 1000)),
    'COURSE_SAVE_EVERY': str(tr.get('save_every', 1000)),
    'COURSE_TRANSITION_WEIGHT': str(tr.get('transition_weight', 1.0)),
    'COURSE_STATE_NOISE_STD': str(tr.get('state_noise_std', 0.0)),
    'COURSE_ACTION_DELTA_SCALE': str(tr.get('action_loss_delta_scale', 1.0)),
    'COURSE_GRAD_CKPT': bstr(tr.get('gradient_checkpointing', False)),
    'COURSE_VLM_LORA': bstr(tr.get('vlm_lora', False)),
    'COURSE_TRAIN_EXPERT_ONLY': bstr(tr.get('train_expert_only', True)),
    'COURSE_TB_PORT': str(tr.get('tensorboard_port', 6007)),
    'COURSE_EVAL_CKPT': str(ev.get('checkpoint', 'best')),
    'COURSE_EVAL_EXEC_HORIZON': str(ev.get('exec_horizon', 10)),
    'COURSE_EVAL_CHUNK_SIZE': str(ev.get('chunk_size', 30)),
    'COURSE_EVAL_OUT_DIR': expand(ev.get('output_dir', '${work_root}/05_openloop_eval')),
    'COURSE_DEPLOY_CKPT': str(dep.get('checkpoint', 'best')),
    'PI05_STATISTICS_SOURCE': os.environ.get('PI05_STATISTICS_SOURCE') or str(dep.get('statistics_source', 'course_g1d_retail_28d')),
    'PI05_RUNTIME_ROOT': os.environ.get('PI05_RUNTIME_ROOT') or expand(dep.get('runtime_root', '${work_root}/06_deploy_runtime')),
    'PI05_HOME_POSE_FILE': os.environ.get('PI05_HOME_POSE_FILE') or expand(dep.get('home_pose_file', '${work_root}/03_prepared_28d/train_start_pose.json')),
    'PI05_SERVER_HOST': os.environ.get('PI05_SERVER_HOST') or str(dep.get('server_host', '127.0.0.1')),
    'PI05_SERVER_PORT': os.environ.get('PI05_SERVER_PORT') or str(dep.get('server_port', 29652)),
    'PI05_DEVICE': os.environ.get('PI05_DEVICE') or str(dep.get('device', 'cuda')),
    'PI05_NETWORK_INTERFACE': iface,
    'PI05_IMAGE_HOST': os.environ.get('PI05_IMAGE_HOST') or str(dep.get('robot_image_host', '192.168.123.164')),
    'PI05_MOBILE_SSH_HOST': os.environ.get('PI05_MOBILE_SSH_HOST') or str(dep.get('robot_ssh_host', 'g1')),
    'PI05_MOBILE_IPC_TIMEOUT_S': os.environ.get('PI05_MOBILE_IPC_TIMEOUT_S') or str(dep.get('mobile_ipc_timeout_s', 0.5)),
    'PI05_MOBILE_REMOTE_CMD': os.environ.get('PI05_MOBILE_REMOTE_CMD') or str(dep.get('mobile_remote_cmd', '')),
    'PI05_TASK_MODE': os.environ.get('PI05_TASK_MODE') or str(dep.get('default_task', 'green_tea')),
    'PI05_EXECUTION_HORIZON': os.environ.get('PI05_EXECUTION_HORIZON') or str(ctl.get('execution_horizon', 10)),
    'PI05_ARM_MAX_VELOCITY': os.environ.get('PI05_ARM_MAX_VELOCITY') or str(ctl.get('arm_max_velocity', 0.8)),
    'PI05_ARM_MAX_ACCEL': os.environ.get('PI05_ARM_MAX_ACCEL') or str(ctl.get('arm_max_accel', 4.0)),
    'PI05_ENVELOPE_GAIN': os.environ.get('PI05_ENVELOPE_GAIN') or str(ctl.get('envelope_gain', 10.0)),
    'PI05_TARGET_EMA': os.environ.get('PI05_TARGET_EMA') or str(ctl.get('target_ema', 0.45)),
    'PI05_TE_AGE_DECAY': os.environ.get('PI05_TE_AGE_DECAY') or str(ctl.get('te_age_decay', 0.50)),
    'PI05_TE_ARRIVAL_RAMP': os.environ.get('PI05_TE_ARRIVAL_RAMP') or str(ctl.get('te_arrival_ramp', 0.20)),
    'PI05_TE_EXPIRATION_RAMP': os.environ.get('PI05_TE_EXPIRATION_RAMP') or str(ctl.get('te_expiration_ramp', 0.20)),
    'PI05_RTC': os.environ.get('PI05_RTC') or bstr(ctl.get('rtc', True)),
    'PI05_RTC_GUIDANCE': os.environ.get('PI05_RTC_GUIDANCE') or str(ctl.get('rtc_guidance', 5.0)),
    'PI05_RTC_SCHEDULE': os.environ.get('PI05_RTC_SCHEDULE') or str(ctl.get('rtc_schedule', 'EXP')),
    'PI05_CHUNK_SMOOTH_PASSES': os.environ.get('PI05_CHUNK_SMOOTH_PASSES') or str(ctl.get('chunk_smooth_passes', 2)),
    'PI05_HOME_TO_TRAIN_START': os.environ.get('PI05_HOME_TO_TRAIN_START') or bstr(ctl.get('home_to_train_start', True)),
    'PI05_HOME_MAX_SPEED': os.environ.get('PI05_HOME_MAX_SPEED') or str(ctl.get('home_max_speed', 0.25)),
    'PI05_SWAP_WRIST_CAMERAS': os.environ.get('PI05_SWAP_WRIST_CAMERAS') or bstr(ctl.get('swap_wrist_cameras', True)),
    'PI05_LOCK_LEFT_ARM': os.environ.get('PI05_LOCK_LEFT_ARM') or bstr(ctl.get('lock_left_arm', True)),
    'PI05_LOCK_LEFT_HAND': os.environ.get('PI05_LOCK_LEFT_HAND') or bstr(ctl.get('lock_left_hand', True)),
}
for k, v in exports.items():
    print(f'export {k}={shlex.quote(v)}')
PY
)"
}

require_filled_path() {
  local name="$1" val="$2"
  if [[ -z "$val" || "$val" == \<* ]]; then
    echo "ERROR: 配置项 $name 尚未填写（当前值: '$val'），请在 $COURSE_CONFIG 中修改或通过命令行参数传入。" >&2
    exit 2
  fi
}
