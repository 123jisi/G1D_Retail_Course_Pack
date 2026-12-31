#!/usr/bin/env bash
# Step 00: Create & verify the two isolated Conda environments on a fresh Linux machine:
#   1) g1d-pi05    (Python 3.12): data conversion, audit, 28D norm, Pi0.5 training, TensorBoard, open-loop eval & policy server
#   2) g1d-control (Python 3.10): real-robot 250 Hz CycloneDDS + Pinocchio + OSQP + ZMQ control worker
# Zero hardcoded user paths; supports optional China mirror (--china-mirror).
set -euo pipefail

# Isolate Conda installs & self-checks from stale ~/.local user-site packages and broken user pip.conf.
export PYTHONNOUSERSITE=1
export PIP_CONFIG_FILE="${PIP_CONFIG_FILE:-/dev/null}"

PACK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ONLY="all"
PI05_ENV="g1d-pi05"
CONTROL_ENV="g1d-control"
CUDA_TAG="cu128"
CHINA_MIRROR=0
WRITE_CONFIG=0
CHECK_ONLY=0
CONFIG_PATH="$PACK_ROOT/config/course_config.json"

usage() {
  cat <<'EOF'
Usage:
  bash bin/00_setup_env.sh [options]

Options:
  --only all|pi05|control    Which environment(s) to create/verify (default: all)
  --pi05-env <name>          Conda env name for training/inference (default: g1d-pi05)
  --control-env <name>       Conda env name for real-robot control (default: g1d-control)
  --cuda cu128|cu124|cu121   PyTorch CUDA wheel index tag (default: cu128; RTX 40/50 series)
  --china-mirror             Use Tsinghua PyPI mirror (pypi.tuna.tsinghua.edu.cn)
  --write-config             Auto-fill infer_python & control_python in config/course_config.json
  --config <path>            Target course_config.json path (used with --write-config)
  --check-only               Skip conda/pip install and only verify imports in existing envs
  -h, --help                 Show this help
EOF
}

while (($#)); do
  case "$1" in
    --only) ONLY="${2:?}"; shift 2 ;;
    --pi05-env) PI05_ENV="${2:?}"; shift 2 ;;
    --control-env) CONTROL_ENV="${2:?}"; shift 2 ;;
    --cuda) CUDA_TAG="${2:?}"; shift 2 ;;
    --china-mirror) CHINA_MIRROR=1; shift ;;
    --write-config) WRITE_CONFIG=1; shift ;;
    --config) CONFIG_PATH="${2:?}"; shift 2 ;;
    --check-only) CHECK_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v conda >/dev/null 2>&1 || {
  echo "ERROR: 未找到 conda 命令，请先安装 Miniconda 并确保已执行 conda init bash。" >&2
  exit 2
}

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

echo "==> [00] 系统检查"
echo "    PACK_ROOT : $PACK_ROOT"
echo "    CONDA_BASE: $CONDA_BASE"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | sed 's/^/    GPU       : /'
else
  echo "    GPU       : 未检测到 nvidia-smi（训练与 GPU 推理需 NVIDIA 显卡驱动）"
fi

PIP_MIRROR_ARGS=()
TORCH_INDEX_URL="https://download.pytorch.org/whl/${CUDA_TAG}"
if [[ "$CHINA_MIRROR" == "1" ]]; then
  PIP_MIRROR_ARGS=(-i https://pypi.tuna.tsinghua.edu.cn/simple)
  echo "    镜像源    : 已启用清华 PyPI 镜像（PyTorch CUDA 仍走 ${TORCH_INDEX_URL}）"
fi

env_python() {
  local env_name="$1"
  local p="$CONDA_BASE/envs/$env_name/bin/python"
  if [[ -x "$p" ]]; then
    echo "$p"
  else
    conda run -n "$env_name" which python 2>/dev/null || true
  fi
}

setup_pi05() {
  local py
  py="$(env_python "$PI05_ENV")"
  if [[ "$CHECK_ONLY" == "0" ]]; then
    if [[ -z "$py" ]]; then
      echo "==> [1/2] 创建训练/数据/推理环境: $PI05_ENV (Python 3.12)"
      conda create -y -n "$PI05_ENV" python=3.12
      py="$(env_python "$PI05_ENV")"
    else
      echo "==> [1/2] 环境 $PI05_ENV 已存在 ($py)，同步依赖..."
    fi
    "$py" -m pip install --upgrade pip "${PIP_MIRROR_ARGS[@]}"
    echo "    安装 PyTorch + torchvision (${CUDA_TAG})..."
    "$py" -m pip install torch torchvision --index-url "$TORCH_INDEX_URL"
    echo "    安装 Pi0.5 数据处理/训练/推理依赖..."
    "$py" -m pip install -r "$PACK_ROOT/config/requirements-pi05.txt" "${PIP_MIRROR_ARGS[@]}"
  fi

  py="$(env_python "$PI05_ENV")"
  [[ -x "$py" ]] || { echo "ERROR: 找不到环境 $PI05_ENV 的 Python" >&2; exit 2; }
  echo "==> 自检 $PI05_ENV ($py)..."
  PYTHONPATH="$PACK_ROOT/deploy/third_party/lerobot/src:$PACK_ROOT/deploy" \
    "$py" -c "
import torch, transformers, peft, accelerate, datasets, draccus, gymnasium, termcolor
import pyarrow, av, cv2, scipy, matplotlib, tensorboard, websockets, msgpack, yaml, zmq
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.configs.train import TrainPipelineConfig
import lerobot.scripts.lerobot_train as _lt
from pi05_deploy.policy import Policy
print('PI05_ENV_OK:', 'torch=', torch.__version__, 'cuda_built=', torch.version.cuda, 'transformers=', transformers.__version__, 'peft=', peft.__version__)
"
}

setup_control() {
  local py
  py="$(env_python "$CONTROL_ENV")"
  if [[ "$CONDA_BASE" == /media/* ]]; then
    echo "WARNING: 检测到 Conda 位于外置介质 ($CONDA_BASE)，强烈建议将 $CONTROL_ENV 建在本机 ext4 盘以避免真机控制 I/O 抖动！" >&2
  fi
  if [[ "$CHECK_ONLY" == "0" ]]; then
    if [[ -z "$py" ]]; then
      echo "==> [2/2] 创建真机控制隔离环境: $CONTROL_ENV (Python 3.10 + Pinocchio + CycloneDDS + OSQP)"
      conda create -y -n "$CONTROL_ENV" --file "$PACK_ROOT/deploy/dependencies/conda-linux-64.explicit"
      py="$(env_python "$CONTROL_ENV")"
    else
      echo "==> [2/2] 环境 $CONTROL_ENV 已存在 ($py)，同步控制轮子与依赖..."
    fi
    export CYCLONEDDS_HOME="$PACK_ROOT/deploy/dependencies/cyclonedds-0.10.2"
    export LD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "$py" -m pip install --no-deps --force-reinstall "$PACK_ROOT/deploy/dependencies/wheels"/cyclonedds-*.whl
    "$py" -m pip install -r "$PACK_ROOT/deploy/dependencies/requirements-control.txt" "${PIP_MIRROR_ARGS[@]}"
    if compgen -G "$PACK_ROOT/deploy/dependencies/runtime_wheels/*.whl" >/dev/null; then
      "$py" -m pip install --no-deps "$PACK_ROOT/deploy/dependencies/runtime_wheels"/*.whl
    fi
  fi

  py="$(env_python "$CONTROL_ENV")"
  [[ -x "$py" ]] || { echo "ERROR: 找不到环境 $CONTROL_ENV 的 Python" >&2; exit 2; }
  echo "==> 自检 $CONTROL_ENV ($py)..."
  local ctrl_lib
  ctrl_lib="$(dirname -- "$py")/../lib"
  CYCLONEDDS_HOME="$PACK_ROOT/deploy/dependencies/cyclonedds-0.10.2" \
  LD_LIBRARY_PATH="$ctrl_lib:$PACK_ROOT/deploy/dependencies/cyclonedds-0.10.2/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  PYTHONPATH="$PACK_ROOT/deploy/robot_adapter/third_party/unitree_sdk2_python:$PACK_ROOT/deploy" \
    "$py" -c "
import cyclonedds, pinocchio, casadi, osqp, zmq, cv2, yaml, unitree_sdk2py
print('CONTROL_ENV_OK:', 'pinocchio=', pinocchio.__version__, 'zmq=', zmq.__version__, 'osqp=', osqp.__version__)
"
}

case "$ONLY" in
  all) setup_pi05; setup_control ;;
  pi05) setup_pi05 ;;
  control) setup_control ;;
  *) echo "ERROR: --only 仅支持 all | pi05 | control" >&2; exit 2 ;;
esac

PI05_PY="$(env_python "$PI05_ENV")"
CTRL_PY="$(env_python "$CONTROL_ENV")"

if [[ "$WRITE_CONFIG" == "1" ]]; then
  if [[ ! -f "$CONFIG_PATH" ]]; then
    cp "$PACK_ROOT/config/course_config.example.json" "$CONFIG_PATH"
    echo "==> 已从模板生成 $CONFIG_PATH"
  fi
  python3 - "$CONFIG_PATH" "$PI05_PY" "$CTRL_PY" <<'PY'
import json, sys
from pathlib import Path
cfg_p, pi05_py, ctrl_py = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cfg = json.loads(cfg_p.read_text(encoding='utf-8'))
cfg.setdefault('paths', {})
if pi05_py:
    cfg['paths']['infer_python'] = pi05_py
if ctrl_py:
    cfg['paths']['control_python'] = ctrl_py
cfg_p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(f"==> 已自动回填 {cfg_p}:")
print("    infer_python  :", cfg['paths'].get('infer_python'))
print("    control_python:", cfg['paths'].get('control_python'))
PY
fi

echo "==> [00] 完成！请确认 config/course_config.json 中已填写："
echo "    1) paths.base_model_dir    （Pi0.5 基座模型目录）"
echo "    2) paths.infer_python      （${PI05_PY:-<请填写>}）"
echo "    3) paths.control_python    （${CTRL_PY:-<请填写>}）"
echo "    4) data.raw_inputs[*].path （任务 1 / 任务 2 数据路径）"
