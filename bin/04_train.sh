#!/usr/bin/env bash
# Step 04: Pi0.5 Delta-Joint 28D-state Frozen-VLM Expert-Only LoRA training & --check-only preflight.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash bin/04_train.sh [--config <course_config.json>] [--check-only] [--steps N] [--resume-from <ckpt_dir>] [-- extra_args...]

Safety reminder:
  Do NOT launch GPU inference or open-loop eval on the same GPU while training is running!
EOF
}

extra=()
steps_override=""
while (($#)); do
  case "$1" in
    --config) COURSE_CONFIG="${2:?}"; shift 2 ;;
    --steps) steps_override="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) extra+=("$1"); shift ;;
  esac
done

course_load_config "$COURSE_CONFIG"
require_filled_path "paths.base_model_dir" "$PI05_BASE_MODEL_DIR"
steps="${steps_override:-$COURSE_TRAIN_STEPS}"

cmd=(
  "$COURSE_INFER_PYTHON" -u "$PACK_ROOT/scripts/train_pi05_delta_joint.py"
  --base-model "$PI05_BASE_MODEL_DIR"
  --output-dir "$COURSE_RUN_DIR"
  --train-dir "$COURSE_PREPARED_DIR/train"
  --eval-dir "$COURSE_PREPARED_DIR/val"
  --dataset-id "$COURSE_DATASET_ID"
  --steps "$steps"
  --batch-size "$COURSE_BATCH_SIZE"
  --grad-accum "$COURSE_GRAD_ACCUM"
  --lora-rank "$COURSE_LORA_RANK"
  --lora-alpha "$COURSE_LORA_ALPHA"
  --lr "$COURSE_LR"
  --warmup-steps "$COURSE_WARMUP_STEPS"
  --weight-decay "$COURSE_WEIGHT_DECAY"
  --eval-every "$COURSE_EVAL_EVERY"
  --save-every "$COURSE_SAVE_EVERY"
  --transition-weight "$COURSE_TRANSITION_WEIGHT"
  --state-noise-std "$COURSE_STATE_NOISE_STD"
  --action-loss-delta-scale "$COURSE_ACTION_DELTA_SCALE"
)
[[ "$COURSE_INCLUDE_CHASSIS_STATE" == "1" ]] && cmd+=(--include-chassis-state)
[[ "$COURSE_GRAD_CKPT" == "1" ]] && cmd+=(--gradient-checkpointing) || cmd+=(--no-gradient-checkpointing)
[[ "$COURSE_VLM_LORA" == "1" ]] && cmd+=(--vlm-lora) || cmd+=(--no-vlm-lora)
[[ "$COURSE_TRAIN_EXPERT_ONLY" == "1" ]] && cmd+=(--train-expert-only) || cmd+=(--no-train-expert-only)
cmd+=("${extra[@]}")
exec "${cmd[@]}"
