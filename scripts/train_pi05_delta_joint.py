#!/usr/bin/env python3
"""Pi0.5 V2 LoRA fine-tuning for Unitree G1-D: Delta Joint + VLM/Expert LoRA.

Upgrades over V1 (ckpt 013260) directly grounded in real-robot root-cause findings:
  1. Action space: 14D DELTA arm joints (via native LeRobot RelativeActionsProcessorStep)
     + 12D absolute hands + 2D absolute chassis (vx, vyaw) = 28D. Zero IK singularity,
     eliminates copy-state shortcut & zero-variance lift noise.
  2. Clean 26D state: 14D arm joints + 12D hands only (excludes torso.height, torso.qvel,
     waist, chassis velocities, tactile). Eliminates -50/-13.2/-2.7 OOD & reverse lock-in.
  3. VLM + Action Expert LoRA (r=32, alpha=32): adapts PaliGemma language_model +
     multi_modal_projector + gemma_expert (q/k/v/o/gate/up/down_proj) + projections
     instead of only 0.031% expert-only q/v_proj.
  4. Transition-weighted sampling (default 3.0x on active arm-lift/grasp/motion frames)
     + training-only proprioceptive state noise (default 0.01 rad) to force visual reliance.
  5. Safe [0, 255] state-token clipping during discretization so "-1" tokens never occur.
  6. Held-out test3 evaluation tracks BOTH flow-matching loss AND open-loop transition
     delta-motion accuracy (detecting copy-state shortcut early).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from functools import wraps
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler, default_collate

PACK_ROOT = Path(__file__).resolve().parents[1]
LEROBOT_SRC = Path(os.environ.get("LEROBOT_SRC") or (PACK_ROOT / "deploy/third_party/lerobot/src"))
if str(LEROBOT_SRC) not in sys.path:
    sys.path.insert(0, str(LEROBOT_SRC))

from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.video_utils import decode_video_frames
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05 import processor_pi05
from lerobot.types import EnvTransition, TransitionKey
from lerobot.utils.constants import OBS_STATE

from build_delta_joint_norm_stats import (
    ACTION_JOINT_INDICES,
    CHUNK_SIZE,
    DEFAULT_OUT,
    RELATIVE_EXCLUDE_JOINTS,
    STATE_JOINT_INDICES,
    TEST_DIR,
    TRAIN_DIR,
    build_norm_stats,
)

BASE_MODEL = Path(os.environ.get("PI05_BASE_MODEL_DIR", ""))
CAMERAS = (
    "observation.images.head_left",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
)
FPS = 30

# OpenPI-aligned VLM + Action Expert LoRA targets (adapts visual-language conditioning + action expert)
V2_LORA_TARGET_MODULES = (
    r"(.*\.paligemma\.model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
    r"|.*\.paligemma\.model\.multi_modal_projector\.linear"
    r"|.*\.gemma_expert\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
    r"|model\.(state_proj|action_in_proj|action_out_proj|time_mlp_in|time_mlp_out|action_time_mlp_in|action_time_mlp_out))"
)
# Exports-aligned Action-Expert-only LoRA targets (strictly freezes vision_tower, paligemma LM, and projector)
EXPERT_ONLY_LORA_TARGET_MODULES = (
    r"(.*\.gemma_expert\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
    r"|model\.(state_proj|action_in_proj|action_out_proj|time_mlp_in|time_mlp_out|action_time_mlp_in|action_time_mlp_out))"
)


def patch_safe_state_tokenizer_clip() -> None:
    """Ensure Pi05PrepareStateTokenizerProcessorStep clips digitized bins to [0, 255]."""
    cls = processor_pi05.Pi05PrepareStateTokenizerProcessorStep
    if getattr(cls, "_safe_clip_patched", False):
        return

    def _safe_call(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        state = transition.get(TransitionKey.OBSERVATION, {}).get(OBS_STATE)
        if state is None:
            raise ValueError("State is required for PI05")
        tasks = transition.get(TransitionKey.COMPLEMENTARY_DATA, {}).get(self.task_key)
        if tasks is None:
            raise ValueError("No task found in complementary data")
        state = deepcopy(state)
        state_np = state.cpu().numpy()
        bins = np.linspace(-1, 1, 256 + 1)[:-1]
        discretized_states = np.clip(np.digitize(state_np, bins=bins) - 1, 0, 255)
        full_prompts = []
        for i, task in enumerate(tasks):
            cleaned_text = task.strip().replace("_", " ").replace("\n", " ")
            state_str = " ".join(map(str, discretized_states[i]))
            full_prompts.append(f"Task: {cleaned_text}, State: {state_str};\nAction: ")
        transition[TransitionKey.COMPLEMENTARY_DATA][self.task_key] = full_prompts
        return transition

    cls.__call__ = _safe_call
    cls._safe_clip_patched = True


def now_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_lerobot_stats(norm_stats_path: Path) -> dict[str, dict[str, np.ndarray]]:
    raw = json.loads(norm_stats_path.read_text(encoding="utf-8"))["norm_stats"]
    stats = {
        "observation.state": {k: np.asarray(v, dtype=np.float32) for k, v in raw["state"].items()},
        "action": {k: np.asarray(v, dtype=np.float32) for k, v in raw["actions"].items()},
    }
    for cam in CAMERAS:
        stats[cam] = {
            "min": np.zeros((3, 1, 1), dtype=np.float32),
            "max": np.ones((3, 1, 1), dtype=np.float32),
            "mean": np.full((3, 1, 1), 0.5, dtype=np.float32),
            "std": np.full((3, 1, 1), 0.25, dtype=np.float32),
        }
    return stats


class G1DDeltaJointDataset:
    """In-memory 26D-state / 28D-joint-action table + PyAV 3-camera reader."""

    def __init__(
        self,
        norm_stats_path: Path,
        *,
        root: Path | None = None,
        evaluation: bool = False,
        eval_windows_per_ep: int = 32,
        state_noise_std: float = 0.0,
        transition_weight: float = 3.0,
    ):
        self.root = root if root is not None else (TEST_DIR if evaluation else TRAIN_DIR)
        self.evaluation = evaluation
        self.state_noise_std = 0.0 if evaluation else float(state_noise_std)
        self.transition_weight = float(transition_weight)
        self.info = json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))
        constraints_path = self.root / "meta/control_constraints.json"
        self.control_constraints = (
            json.loads(constraints_path.read_text(encoding="utf-8")) if constraints_path.exists() else {}
        )
        tasks = [json.loads(l) for l in (self.root / "meta/tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.task_map = {int(t["task_index"]): t["task"] for t in tasks}

        self.episodes: list[dict] = []
        states, actions, timestamps, task_indices = [], [], [], []
        offset = 0
        for ep in range(self.info["total_episodes"]):
            tbl = pq.read_table(self.root / f"data/chunk-000/episode_{ep:06d}.parquet")
            n = tbl.num_rows
            s = np.stack(tbl["observation.state"].to_numpy()).astype(np.float32)[:, STATE_JOINT_INDICES]
            a = np.stack(tbl["action"].to_numpy()).astype(np.float32)[:, ACTION_JOINT_INDICES]
            ts = tbl["timestamp"].to_numpy().reshape(-1).astype(np.float64)
            ti = tbl["task_index"].to_numpy().reshape(-1).astype(np.int64)
            videos = {c: str(self.root / f"videos/chunk-000/{c}/episode_{ep:06d}.mp4") for c in CAMERAS}
            self.episodes.append({"ep": ep, "offset": offset, "frames": n, "videos": videos})
            states.append(s)
            actions.append(a)
            timestamps.append(ts)
            task_indices.append(ti)
            offset += n

        self.s = np.concatenate(states, axis=0)
        self.a = np.concatenate(actions, axis=0)
        self.ts = np.concatenate(timestamps, axis=0)
        self.ti = np.concatenate(task_indices, axis=0)

        if evaluation:
            anchors = []
            for e in self.episodes:
                max_start = max(1, e["frames"] - CHUNK_SIZE)
                for fr in np.linspace(0, max_start, eval_windows_per_ep).round().astype(int):
                    anchors.append((e["ep"], int(fr)))
            self.anchors = np.asarray(anchors, dtype=np.int32)
            self.sample_weights = np.ones(len(self.anchors), dtype=np.float64)
            self.transition_frame_count = 0
        else:
            anchors = []
            weights = []
            trans_cnt = 0
            for e in self.episodes:
                off, n = e["offset"], e["frames"]
                for fr in range(n):
                    anchors.append((e["ep"], fr))
                    fr_end = min(n - 1, fr + CHUNK_SIZE - 1)
                    # Detect high-value transition frames: right-arm lift/rotation (>0.20 rad in 1s)
                    # or right-hand grasp/release (>0.05 in 1s)
                    dq_r = float(np.max(np.abs(self.a[off + fr_end, 7:14] - self.s[off + fr, 7:14])))
                    dh_r = float(np.max(np.abs(self.a[off + fr_end, 20:26] - self.s[off + fr, 20:26])))
                    is_trans = (dq_r > 0.20) or (dh_r > 0.05)
                    if is_trans:
                        trans_cnt += 1
                        weights.append(self.transition_weight)
                    else:
                        weights.append(1.0)
            self.anchors = np.asarray(anchors, dtype=np.int32)
            self.sample_weights = np.asarray(weights, dtype=np.float64)
            self.transition_frame_count = trans_cnt

        state_names = [self.info["features"]["observation.state"]["names"][i] for i in STATE_JOINT_INDICES]
        action_names = [self.info["features"]["action"]["names"][i] for i in ACTION_JOINT_INDICES]
        self.state_names = state_names
        self.action_names = action_names
        self.fixed_state_indices = []
        for key, names, data in (
            ("fixed_state", state_names, self.s),
            ("fixed_action", action_names, self.a),
        ):
            for name, value in self.control_constraints.get(key, {}).items():
                if name not in names:
                    continue  # The archive also contains base.* channels outside the V2 model.
                index = names.index(name)
                if not np.all(data[:, index] == np.float32(value)):
                    raise ValueError(f"{self.root}: {name} differs from its fixed value {value}")
                if key == "fixed_state":
                    self.fixed_state_indices.append(index)
        initial_indices = [
            state_names.index(name) for name in self.control_constraints.get("fixed_state_from_episode_start", [])
        ]
        if initial_indices:
            for episode in self.episodes:
                start = episode["offset"]
                episode_states = self.s[start : start + episode["frames"], initial_indices]
                if not np.all(episode_states == episode_states[0]):
                    raise ValueError(f"{self.root}: episode {episode['ep']} does not hold its initial state")
            self.fixed_state_indices.extend(initial_indices)
        task = self.control_constraints.get("task")
        if task is not None and set(self.task_map.values()) != {task}:
            raise ValueError(f"{self.root}: task labels differ from the control constraints")

        features = {
            cam: {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channel"]}
            for cam in CAMERAS
        }
        features["observation.state"] = {
            "dtype": "float32",
            "shape": [len(STATE_JOINT_INDICES)],
            "names": state_names,
        }
        features["action"] = {
            "dtype": "float32",
            "shape": [len(ACTION_JOINT_INDICES)],
            "names": action_names,
        }
        self.meta = SimpleNamespace(
            features=features,
            stats=load_lerobot_stats(norm_stats_path),
            camera_keys=list(CAMERAS),
            fps=FPS,
            robot_type=self.info.get("robot_type", "unitree_g1d"),
            info={"fps": FPS},
        )
        self.num_frames = len(self.anchors)
        self.num_episodes = len(self.episodes)

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, idx: int) -> dict:
        ep_idx, frame = map(int, self.anchors[idx])
        e = self.episodes[ep_idx]
        g_start = e["offset"] + frame
        ts = float(self.ts[g_start])

        raw_indices = frame + np.arange(CHUNK_SIZE)
        is_pad = raw_indices >= e["frames"]
        clamped = np.minimum(raw_indices, e["frames"] - 1) + e["offset"]

        obs_state = self.s[g_start].copy()
        action_chunk = self.a[clamped].copy()
        if self.state_noise_std > 0.0:
            # Training-only proprioceptive jitter: prevents exact copy-state shortcut.
            # Notice RelativeActionsProcessorStep subtracts obs_state from action[:, :14],
            # so adding small noise to obs_state trains the policy to correct perturbations back to target!
            noise = np.zeros_like(obs_state)
            noise[:14] = np.random.normal(0.0, self.state_noise_std, size=14).astype(np.float32)
            noise[14:26] = np.random.normal(0.0, 0.5 * self.state_noise_std, size=12).astype(np.float32)
            noise[self.fixed_state_indices] = 0.0
            obs_state = obs_state + noise
            obs_state[14:26] = np.clip(obs_state[14:26], 0.0, 1.0)

        item = {
            "observation.state": torch.from_numpy(obs_state),
            "action": torch.from_numpy(action_chunk),
            "action_is_pad": torch.from_numpy(is_pad.copy()),
            "task": self.task_map[int(self.ti[g_start])],
            "episode_index": torch.tensor(ep_idx, dtype=torch.int64),
            "frame_index": torch.tensor(frame, dtype=torch.int64),
        }
        for cam in CAMERAS:
            vid = decode_video_frames(e["videos"][cam], [ts], tolerance_s=0.05, backend="pyav")
            img = vid[0]
            if img.dtype == torch.uint8:
                img = img.float() / 255.0
            item[cam] = img
        return item


def build_train_config(
    output_dir: Path,
    action_names: list[str],
    steps: int,
    batch_size: int,
    grad_accum: int,
    lora_rank: int,
    lora_alpha: int | float | None = None,
    eval_every: int = 500,
    resume_from: Path | None = None,
    gradient_checkpointing: bool = True,
    warmup_steps: int = 300,
    lr: float = 5e-5,
    action_loss_delta_scale: float = 0.2,
    enable_vlm_lora: bool = True,
    train_expert_only: bool = False,
    train_dir: Path = TRAIN_DIR,
    dataset_id: str = "unitree/g1d_pick_up_cola_delta_joint_train35",
    weight_decay: float = 1e-2,
) -> TrainPipelineConfig:
    cfg_path = output_dir / "resolved_train_config.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = {
        "output_dir": str(output_dir / "checkpoints_work"),
        "job_name": (
            "g1d_pick_up_cola_delta_joint_pi05_v2" if train_dir == TRAIN_DIR
            else dataset_id.rsplit("/", 1)[-1]
        ),
        "resume": resume_from is not None,
        "checkpoint_path": str(resume_from) if resume_from is not None else None,
        "seed": 42,
        "cudnn_deterministic": False,
        "num_workers": 2,
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "prefetch_factor": 2,
        "persistent_workers": True,
        "steps": steps,
        "eval_freq": 0,
        "log_freq": 25,
        "tolerance_s": 0.05,
        "save_checkpoint": True,
        "save_freq": eval_every,
        "use_policy_training_preset": True,
        "optimizer": None,
        "scheduler": None,
        "rename_map": {},
        "dataset": {
            "repo_id": dataset_id,
            "root": str(train_dir),
            "episodes": None,
            "image_transforms": {"enable": False},
            "revision": None,
            "use_imagenet_stats": True,
            "video_backend": "pyav",
            "return_uint8": False,
            "streaming": False,
        },
        "eval": {"n_episodes": 3, "batch_size": 0, "use_async_envs": False},
        "wandb": {"enable": False, "disable_artifact": True, "project": "g1d_pi05_v2"},
        "peft": {
            "method_type": "LORA",
            "r": lora_rank,
            "lora_alpha": float(lora_alpha) if lora_alpha is not None else float(lora_rank),
            "target_modules": (
                EXPERT_ONLY_LORA_TARGET_MODULES
                if train_expert_only
                else (V2_LORA_TARGET_MODULES if enable_vlm_lora else None)
            ),
            "full_training_modules": None,
            "init_type": None,
        },
        "policy": {
            "type": "pi05",
            "n_obs_steps": 1,
            "device": "cuda",
            "use_amp": False,
            "use_peft": resume_from is not None,
            "push_to_hub": False,
            "repo_id": None,
            "pretrained_path": str(resume_from / "pretrained_model") if resume_from is not None else str(BASE_MODEL),
            "paligemma_variant": "gemma_2b",
            "action_expert_variant": "gemma_300m",
            "dtype": "bfloat16",
            "chunk_size": CHUNK_SIZE,
            "n_action_steps": CHUNK_SIZE,
            "max_state_dim": 32,
            "max_action_dim": 32,
            "num_inference_steps": 5,
            "use_relative_actions": True,
            "relative_exclude_joints": list(RELATIVE_EXCLUDE_JOINTS),
            "action_feature_names": list(action_names),
            "action_loss_delta_scale": float(action_loss_delta_scale),
            "image_resolution": [224, 224],
            "empty_cameras": 0,
            "tokenizer_max_length": 200,
            "tokenizer_name": str(BASE_MODEL / "tokenizer"),
            "normalization_mapping": {
                "VISUAL": "IDENTITY",
                "STATE": "QUANTILES",
                "ACTION": "QUANTILES",
            },
            "gradient_checkpointing": gradient_checkpointing,
            "compile_model": False,
            "freeze_vision_encoder": True,
            "train_expert_only": bool(train_expert_only),
            "optimizer_lr": float(lr),
            "optimizer_betas": [0.9, 0.95],
            "optimizer_eps": 1e-08,
            "optimizer_weight_decay": float(weight_decay),
            "optimizer_grad_clip_norm": 1.0,
            "scheduler_warmup_steps": warmup_steps,
            "scheduler_decay_steps": steps,
            "scheduler_decay_lr": float(lr) * 0.1,
            "input_features": {
                **{c: {"type": "VISUAL", "shape": [3, 480, 640]} for c in CAMERAS},
                "observation.state": {"type": "STATE", "shape": [len(STATE_JOINT_INDICES)]},
            },
            "output_features": {
                "action": {"type": "ACTION", "shape": [len(ACTION_JOINT_INDICES)]},
            },
        },
    }
    write_json(cfg_path, cfg_dict)
    return TrainPipelineConfig.from_pretrained(cfg_path)


def run_preflight(
    cfg: TrainPipelineConfig,
    out_dir: Path,
    norm_stats_path: Path,
    *,
    transition_weight: float,
    state_noise_std: float,
    audit_lora_on_cpu: bool = True,
    eval_dir: Path = TEST_DIR,
) -> None:
    patch_safe_state_tokenizer_clip()
    ds_tr = G1DDeltaJointDataset(
        norm_stats_path,
        root=Path(cfg.dataset.root),
        evaluation=False,
        state_noise_std=0.0,  # deterministic exact roundtrip check first
        transition_weight=transition_weight,
    )
    ds_ev = G1DDeltaJointDataset(norm_stats_path, root=eval_dir, evaluation=True)
    if ds_tr.state_names != ds_ev.state_names or ds_tr.action_names != ds_ev.action_names:
        raise ValueError("Train/eval state or action joint ordering differs")
    if ds_tr.control_constraints != ds_ev.control_constraints:
        raise ValueError("Train/eval control constraints differ")

    cpu_cfg = TrainPipelineConfig.from_pretrained(out_dir / "resolved_train_config.json")
    cpu_cfg.policy.device = "cpu"
    pre, post = make_pre_post_processors(cpu_cfg.policy, dataset_stats=ds_tr.meta.stats)

    # Verify relative mask matches [True]*14 + [False]*14 exactly
    rel_step = pre.steps[2]
    mask = rel_step._build_mask(len(ACTION_JOINT_INDICES))
    expected_mask = [True] * 14 + [False] * 14
    if mask != expected_mask:
        raise RuntimeError(f"Relative mask mismatch: got {mask}, expected {expected_mask}")

    samples = [ds_tr[0], ds_tr[len(ds_tr) // 3], ds_ev[len(ds_ev) // 2], ds_tr[-1]]
    raw = default_collate(samples)
    exp_a = raw["action"].clone()
    exp_s = raw["observation.state"].clone()
    proc = pre(raw)

    # Verify state quantile normalization
    q_s = ds_tr.meta.stats["observation.state"]
    manual_s = 2.0 * (exp_s - torch.tensor(q_s["q01"])) / (torch.tensor(q_s["q99"]) - torch.tensor(q_s["q01"])) - 1.0
    s_err = float((manual_s - proc["observation.state"].cpu()).abs().max())

    # Verify relative action normalization: proc["action"] == norm(raw_action - state_offset)
    expected_rel = exp_a.clone()
    expected_rel[:, :, :14] -= exp_s[:, None, :14]
    q_a = ds_tr.meta.stats["action"]
    manual_a_norm = 2.0 * (expected_rel - torch.tensor(q_a["q01"])) / (torch.tensor(q_a["q99"]) - torch.tensor(q_a["q01"])) - 1.0
    a_rel_norm_err = float((manual_a_norm - proc["action"].cpu()).abs().max())

    # Verify full postprocessor roundtrip: unnormalize + AbsoluteActionsProcessorStep -> exact absolute action
    rec_a = post(proc["action"])
    if isinstance(rec_a, dict):
        rec_a = rec_a["action"]
    a_roundtrip_err = float((rec_a.cpu() - exp_a).abs().max())

    # Verify zero illegal "-1" tokens in discretized prompt even on extreme OOD state
    ood_raw = deepcopy(raw)
    ood_raw["observation.state"][0, :] = -10.0
    ood_raw["observation.state"][1, :] = +10.0
    ood_proc = pre(ood_raw)
    tasks = ood_proc.get("task", [])
    bins = [prompt.split("State: ", 1)[1].split(";", 1)[0].split() for prompt in tasks]
    if len(bins) != len(samples) or any(
        len(row) != len(STATE_JOINT_INDICES) or any(not 0 <= int(value) <= 255 for value in row)
        for row in bins
    ) or set(bins[0]) != {"0"} or set(bins[1]) != {"255"}:
        raise RuntimeError("Out-of-range state did not produce the expected clipped token bins")

    if max(s_err, a_rel_norm_err, a_roundtrip_err) > 1e-4:
        raise RuntimeError(
            f"Normalization/relative roundtrip check failed: s_err={s_err}, a_rel_norm_err={a_rel_norm_err}, roundtrip={a_roundtrip_err}"
        )

    lora_audit = None
    if audit_lora_on_cpu:
        import dataclasses
        from lerobot.policies.factory import make_policy

        cpu_policy = make_policy(cfg=cpu_cfg.policy, ds_meta=ds_tr.meta, rename_map={})
        # Apply PEFT exactly as lerobot_train does
        if cpu_cfg.peft is not None:
            cpu_policy = cpu_policy.wrap_with_peft(peft_cli_overrides=dataclasses.asdict(cpu_cfg.peft))
        trainable = sum(p.numel() for p in cpu_policy.parameters() if p.requires_grad)
        total = sum(p.numel() for p in cpu_policy.parameters())
        groups = {"paligemma_lm": 0, "multi_modal_projector": 0, "gemma_expert": 0, "projections": 0, "other": 0}
        for name, p in cpu_policy.named_parameters():
            if not p.requires_grad:
                continue
            if "paligemma.model.language_model" in name:
                groups["paligemma_lm"] += p.numel()
            elif "multi_modal_projector" in name:
                groups["multi_modal_projector"] += p.numel()
            elif "gemma_expert" in name:
                groups["gemma_expert"] += p.numel()
            elif any(k in name for k in ("state_proj", "action_in_proj", "action_out_proj", "time_mlp")):
                groups["projections"] += p.numel()
            else:
                groups["other"] += p.numel()
        lora_audit = {
            "trainable_params": trainable,
            "total_params": total,
            "trainable_pct": round(100.0 * trainable / total, 4),
            "lora_r": cpu_cfg.peft.r if cpu_cfg.peft else None,
            "groups": groups,
        }
        del cpu_policy

    proof = {
        "at": now_iso(),
        "version": "g1d_pi05_delta_joint_v2",
        "train_episodes": ds_tr.num_episodes,
        "train_frames": len(ds_tr),
        "transition_frames": ds_tr.transition_frame_count,
        "transition_frame_pct": round(100.0 * ds_tr.transition_frame_count / len(ds_tr), 2),
        "transition_weight": transition_weight,
        "state_noise_std": state_noise_std,
        "test_episodes": ds_ev.num_episodes,
        "test_eval_windows": len(ds_ev),
        "cameras": list(CAMERAS),
        "state_dim": len(STATE_JOINT_INDICES),
        "action_dim": len(ACTION_JOINT_INDICES),
        "use_relative_actions": True,
        "relative_mask_verified": True,
        "action_loss_delta_scale": cfg.policy.action_loss_delta_scale,
        "batch_size": cfg.batch_size,
        "grad_accum": cfg.gradient_accumulation_steps,
        "effective_batch_size": cfg.batch_size * cfg.gradient_accumulation_steps,
        "lr": cfg.policy.optimizer_lr,
        "gradient_checkpointing": cfg.policy.gradient_checkpointing,
        "state_norm_err": s_err,
        "action_rel_norm_err": a_rel_norm_err,
        "action_roundtrip_err": a_roundtrip_err,
        "ood_neg_token_blocked": True,
        "lora_audit": lora_audit,
        "norm_stats_path": str(norm_stats_path),
        "control_constraints": ds_tr.control_constraints,
        "train_dir": str(ds_tr.root),
        "eval_dir": str(ds_ev.root),
        "output_dir": str(out_dir),
    }
    write_json(out_dir / "preflight_report.json", proof)
    print("PREFLIGHT_V2_OK:", json.dumps(proof, ensure_ascii=False, indent=2), flush=True)


def run_train(
    cfg: TrainPipelineConfig,
    out_dir: Path,
    norm_stats_path: Path,
    steps: int,
    eval_every: int,
    save_every: int,
    *,
    state_noise_std: float,
    transition_weight: float,
    resume_from: Path | None = None,
    eval_dir: Path = TEST_DIR,
) -> None:
    import lerobot.scripts.lerobot_train as lt

    patch_safe_state_tokenizer_clip()
    ds_tr = G1DDeltaJointDataset(
        norm_stats_path,
        root=Path(cfg.dataset.root),
        evaluation=False,
        state_noise_std=state_noise_std,
        transition_weight=transition_weight,
    )
    ds_ev = G1DDeltaJointDataset(norm_stats_path, root=eval_dir, evaluation=True)
    eval_loader = DataLoader(
        ds_ev,
        batch_size=cfg.batch_size,
        num_workers=2,
        shuffle=False,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        multiprocessing_context="spawn",
    )

    resume_step = 0
    if resume_from is not None:
        step_file = resume_from / "training_state" / "training_step.json"
        if step_file.exists():
            resume_step = int(json.loads(step_file.read_text())["step"])

    best_loss = float("inf")
    best_step = None
    best_json = out_dir / "best.json"
    if resume_from is not None and best_json.exists():
        bdata = json.loads(best_json.read_text())
        best_loss = float(bdata.get("test_loss", float("inf")))
        best_step = bdata.get("step")

    state = {
        "best_loss": best_loss,
        "best_step": best_step,
        "best_owned": None,
        "updates": resume_step,
        "accum_losses": [],
        "preprocessor": None,
        "postprocessor": None,
    }

    stock_save = lt.save_checkpoint
    stock_opt = lt.make_optimizer_and_scheduler
    stock_processors = lt.make_pre_post_processors
    stock_update = lt.update_policy
    stock_make = lt.make_policy
    stock_dataloader_init = DataLoader.__init__

    # Accelerate checks the DataLoader type and reuses its batch sampler when sharding.
    @wraps(stock_dataloader_init)
    def init_training_dataloader(loader, dataset, *args, **kwargs):
        if kwargs.get("num_workers", 0) > 0:
            kwargs.setdefault("multiprocessing_context", "spawn")
        if dataset is ds_tr and transition_weight > 1.0 and kwargs.get("batch_sampler") is None:
            kwargs.pop("shuffle", None)
            kwargs["sampler"] = WeightedRandomSampler(
                weights=torch.from_numpy(ds_tr.sample_weights),
                num_samples=len(ds_tr),
                replacement=True,
            )
        stock_dataloader_init(loader, dataset, *args, **kwargs)

    def evaluate(policy, prep, post, step: int) -> dict:
        was_training = policy.training
        policy.eval()
        losses = []
        openloop_dq_mae = []
        openloop_gt_dq_mag = []
        openloop_pred_dq_mag = []
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.inference_mode():
            for i, batch in enumerate(eval_loader):
                torch.manual_seed(20261208 + i)
                torch.cuda.manual_seed_all(20261208 + i)
                proc = prep(batch)
                v, _ = policy.forward(proc, reduction="none")
                if not torch.isfinite(v).all():
                    raise RuntimeError(f"Non-finite test loss at step {step}")
                losses.extend(v.float().cpu().tolist())
                # Probe four evenly spaced anchors in every evaluation episode.
                windows_per_episode = len(ds_ev) // ds_ev.num_episodes
                probe_stride = max(1, windows_per_episode // 4)
                probe_rows = [
                    row for row in range(len(v))
                    if (i * cfg.batch_size + row) % windows_per_episode % probe_stride == 0
                ]
                if probe_rows and post is not None:
                    probe = {
                        key: value[probe_rows] if torch.is_tensor(value) else [value[row] for row in probe_rows]
                        for key, value in batch.items()
                    }
                    pred_norm = policy.predict_action_chunk(prep(probe))
                    pred_abs = post(pred_norm)
                    if isinstance(pred_abs, dict):
                        pred_abs = pred_abs["action"]
                    pred_abs = pred_abs[:, :CHUNK_SIZE, :28].float().cpu()
                    gt_abs = probe["action"][:, :CHUNK_SIZE, :28].float().cpu()
                    st_q = probe["observation.state"][:, None, :14].float().cpu()
                    gt_dq = gt_abs[:, :, 7:14] - st_q[:, :, 7:14]
                    pr_dq = pred_abs[:, :, 7:14] - st_q[:, :, 7:14]
                    openloop_dq_mae.extend((pr_dq - gt_dq).abs().mean(dim=(1, 2)).tolist())
                    openloop_gt_dq_mag.extend(gt_dq.abs().mean(dim=(1, 2)).tolist())
                    openloop_pred_dq_mag.extend(pr_dq.abs().mean(dim=(1, 2)).tolist())
        policy.train(was_training)
        mean_loss = float(np.mean(losses))
        report = {
            "at": now_iso(),
            "step": step,
            "test_loss": mean_loss,
            "test_episodes": ds_ev.num_episodes,
            "test_windows": len(losses),
            "right_arm_probe_windows": len(openloop_dq_mae),
            "right_arm_dq_mae_rad": round(float(np.mean(openloop_dq_mae)), 4) if openloop_dq_mae else None,
            "right_arm_gt_dq_mean_rad": round(float(np.mean(openloop_gt_dq_mag)), 4) if openloop_gt_dq_mag else None,
            "right_arm_pred_dq_mean_rad": round(float(np.mean(openloop_pred_dq_mag)), 4) if openloop_pred_dq_mag else None,
        }
        write_json(out_dir / f"evaluation_{step:06d}.json", report)
        with (out_dir / "eval_metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(report) + "\n")
        print(
            f"TEST_EVAL step={step} test_loss={mean_loss:.6f} "
            f"dq_mae={report['right_arm_dq_mae_rad']} gt_dq={report['right_arm_gt_dq_mean_rad']} "
            f"pred_dq={report['right_arm_pred_dq_mean_rad']}",
            flush=True,
        )
        return report

    def wrapped_make_policy(*args, **kwargs):
        policy_cfg = kwargs.get("cfg", args[0] if args else None)
        if policy_cfg is not None and getattr(policy_cfg, "pretrained_path", None) is not None:
            policy_cfg.pretrained_path = str(policy_cfg.pretrained_path)
        return stock_make(*args, **kwargs)

    def wrapped_processors(*args, **kwargs):
        pre, post = stock_processors(*args, **kwargs)
        state["preprocessor"] = pre
        state["postprocessor"] = post
        return pre, post

    def wrapped_opt(active_cfg, policy):
        trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        total = sum(p.numel() for p in policy.parameters())
        write_json(out_dir / "lora_audit.json", {
            "at": now_iso(),
            "trainable_params": trainable,
            "total_params": total,
            "trainable_pct": round(100.0 * trainable / total, 4),
            "lora_r": active_cfg.peft.r if active_cfg.peft else None,
        })
        print(f"LORA_AUDIT trainable={trainable}/{total} ({100.0*trainable/total:.3f}%)", flush=True)
        opt, sched = stock_opt(active_cfg, policy)
        if resume_from is None:
            evaluate(policy, state["preprocessor"], state["postprocessor"], 0)
        return opt, sched

    def wrapped_update(*args, **kwargs):
        metrics, output = stock_update(*args, **kwargs)
        state["accum_losses"].append(float(output["loss"]))
        accelerator = kwargs.get("accelerator", args[5] if len(args) > 5 else None)
        if accelerator is None or accelerator.sync_gradients:
            state["updates"] += 1
            step = state["updates"]
            mean_step_loss = float(np.mean(state["accum_losses"]))
            state["accum_losses"].clear()
            if step <= 5 or step % 25 == 0:
                grad = getattr(metrics.grad_norm, "val", None)
                row = {
                    "at": now_iso(),
                    "step": step,
                    "loss": mean_step_loss,
                    "grad_norm": float(grad) if grad is not None else None,
                    "vram_alloc_mib": round(torch.cuda.memory_allocated() / (1024**2), 1),
                    "vram_peak_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
                }
                with (out_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                write_json(out_dir / "progress.json", row)
        return metrics, output

    def wrapped_save(checkpoint_dir: Path, step: int, cfg, policy, optimizer, **kwargs):
        report = evaluate(policy, kwargs["preprocessor"], kwargs.get("postprocessor", state["postprocessor"]), step)
        improved = report["test_loss"] < state["best_loss"]
        is_full_save = (step % save_every == 0) or (step == steps)
        saved_dir = None
        if is_full_save:
            target_dir = out_dir / "checkpoints" / f"{step:06d}"
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            pending = target_dir.with_name(f".pending-{target_dir.name}")
            if pending.exists():
                shutil.rmtree(pending)
            stock_save(pending, step, cfg, policy, optimizer, **kwargs)
            if target_dir.exists():
                shutil.rmtree(target_dir)
            pending.rename(target_dir)
            saved_dir = target_dir
            write_json(
                out_dir / "checkpoints" / "latest.json",
                {
                    "step": step,
                    "path": str(target_dir),
                    "rel_path": target_dir.relative_to(out_dir).as_posix(),
                },
            )
            print(f"SAVED_CHECKPOINT step={step} path={target_dir}", flush=True)

        if improved:
            if saved_dir is None:
                cand_dir = out_dir / "best_weights" / f"{step:06d}"
                cand_dir.parent.mkdir(parents=True, exist_ok=True)
                pending = cand_dir.with_name(f".pending-{cand_dir.name}")
                if pending.exists():
                    shutil.rmtree(pending)
                pending.mkdir(parents=True, exist_ok=True)
                pm = pending / "pretrained_model"
                policy.save_pretrained(pm)
                cfg.save_pretrained(pm)
                kwargs["preprocessor"].save_pretrained(pm)
                kwargs["postprocessor"].save_pretrained(pm)
                if cand_dir.exists():
                    shutil.rmtree(cand_dir)
                pending.rename(cand_dir)
                saved_for_best = cand_dir
                owned = cand_dir
            else:
                saved_for_best = saved_dir
                owned = None
            prev_owned = state["best_owned"]
            state["best_owned"] = owned
            state["best_loss"] = report["test_loss"]
            state["best_step"] = step
            write_json(out_dir / "best.json", {
                "at": now_iso(),
                "step": step,
                "test_loss": report["test_loss"],
                "right_arm_dq_mae_rad": report["right_arm_dq_mae_rad"],
                "path": str(saved_for_best),
                "rel_path": saved_for_best.relative_to(out_dir).as_posix(),
            })
            if prev_owned is not None and prev_owned != saved_for_best and prev_owned.exists():
                shutil.rmtree(prev_owned)

    lt.make_policy = wrapped_make_policy
    lt.make_pre_post_processors = wrapped_processors
    lt.make_optimizer_and_scheduler = wrapped_opt
    lt.update_policy = wrapped_update
    lt.save_checkpoint = wrapped_save
    lt.update_last_checkpoint = lambda p: None
    with patch.object(DataLoader, "__init__", init_training_dataloader):
        if resume_from is not None:
            from lerobot.utils.utils import init_logging

            init_logging()
            sys.argv = [sys.argv[0], f"--config_path={resume_from / 'pretrained_model' / 'train_config.json'}"]
            cfg.resume = True
            cfg.checkpoint_path = resume_from
            cfg.policy.pretrained_path = str(resume_from / "pretrained_model")
            if cfg.optimizer is None:
                cfg.optimizer = cfg.policy.get_optimizer_preset()
            if cfg.scheduler is None:
                cfg.scheduler = cfg.policy.get_scheduler_preset()
            lt.train.__wrapped__(cfg, dataset_factory=lambda _: ds_tr)
        else:
            sys.argv = [sys.argv[0], f"--config_path={out_dir / 'resolved_train_config.json'}"]
            lt.train(cfg, dataset_factory=lambda _: ds_tr)

    write_json(out_dir / "training_finished.json", {
        "at": now_iso(),
        "steps": steps,
        "best_step": state["best_step"],
        "best_loss": state["best_loss"],
    })
    print("TRAINING_V2_FINISHED", flush=True)


def main() -> None:
    try:
        torch.multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", type=Path, default=None, help="Path to Pi0.5 base model directory (or set PI05_BASE_MODEL_DIR)")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    ap.add_argument("--eval-dir", type=Path, default=TEST_DIR)
    ap.add_argument("--dataset-id", default="unitree/g1d_pick_up_cola_delta_joint_train35")
    ap.add_argument("--protect-narrow-channels", action="store_true")
    ap.add_argument("--minimum-quantile-spans", nargs=2, type=float, metavar=("STATE", "ACTION"))
    ap.add_argument("--left-arm-delta-min-span", type=float, metavar="RAD")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=None, help="Explicit LoRA alpha (defaults to lora_rank so scaling=1.0)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--include-chassis-state", action="store_true", help="Append measured chassis [vx, wz] (raw77[75,76]) to observation.state -> 28D")
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--transition-weight", type=float, default=3.0)
    ap.add_argument("--state-noise-std", type=float, default=0.01)
    ap.add_argument("--action-loss-delta-scale", type=float, default=0.2)
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--vlm-lora", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--train-expert-only", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--resume-from", type=Path, default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--skip-cpu-lora-audit", action="store_true")
    args = ap.parse_args()

    global BASE_MODEL, STATE_JOINT_INDICES
    if args.base_model is not None:
        BASE_MODEL = args.base_model
    if not str(BASE_MODEL) or not BASE_MODEL.exists():
        ap.error("Base model directory is required: pass --base-model <path> or set PI05_BASE_MODEL_DIR")
    if args.include_chassis_state:
        STATE_JOINT_INDICES = tuple(list(STATE_JOINT_INDICES) + [75, 76])

    if args.train_dir.resolve() == args.eval_dir.resolve():
        ap.error("Train and evaluation datasets must be different")
    norm_stats_path = args.output_dir / "norm_stats.json"
    norm_meta_path = args.output_dir / "norm_metadata.json"
    if not norm_stats_path.exists():
        prep_norm = args.train_dir.parent / "norm_stats.json"
        prep_meta = args.train_dir.parent / "norm_metadata.json"
        if prep_norm.is_file() and prep_meta.is_file():
            args.output_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prep_norm, norm_stats_path)
            shutil.copy2(prep_meta, norm_meta_path)
        elif args.include_chassis_state:
            raise FileNotFoundError(
                f"Missing 28D norm_stats.json in {args.output_dir} (or {args.train_dir.parent}); "
                "run `bash bin/03_prepare_and_norm.sh` first."
            )
        else:
            norm_stats_path, _ = build_norm_stats(
                args.train_dir, args.output_dir, protect_narrow_channels=args.protect_narrow_channels,
                minimum_quantile_spans=args.minimum_quantile_spans,
                left_arm_delta_min_span=args.left_arm_delta_min_span,
            )
    norm_metadata = json.loads(norm_meta_path.read_text(encoding="utf-8"))
    recorded_ds = Path(norm_metadata["dataset"])
    ds_mismatch = (
        recorded_ds.resolve() != args.train_dir.resolve()
        if recorded_ds.exists()
        else recorded_ds.name != args.train_dir.name
    )
    if (
        ds_mismatch
        or int(norm_metadata.get("state_dim", len(STATE_JOINT_INDICES))) != len(STATE_JOINT_INDICES)
        or norm_metadata.get("protect_narrow_channels", False) != args.protect_narrow_channels
        or norm_metadata.get("minimum_quantile_spans") != args.minimum_quantile_spans
        or norm_metadata.get("left_arm_delta_min_span") != args.left_arm_delta_min_span
        or norm_metadata.get("chunk_stride", 1) != 1
        or hashlib.sha256(norm_stats_path.read_bytes()).hexdigest() != norm_metadata["norm_stats_sha256"]
    ):
        raise ValueError("Existing norm stats do not match the requested training dataset and preprocessing")

    info = json.loads((args.train_dir / "meta/info.json").read_text(encoding="utf-8"))
    action_names = [info["features"]["action"]["names"][i] for i in ACTION_JOINT_INDICES]
    if norm_metadata["fit_frames"] != info["total_frames"] or norm_metadata["fit_episodes"] != info["total_episodes"]:
        raise ValueError("Norm statistics counts differ from the current training dataset")
    train_constraints = args.train_dir / "meta/control_constraints.json"
    if train_constraints.exists() and (
        norm_metadata.get("control_constraints") != json.loads(train_constraints.read_text(encoding="utf-8"))
    ):
        raise ValueError("Norm statistics were generated for different training control constraints")

    cfg = build_train_config(
        args.output_dir,
        action_names,
        args.steps,
        args.batch_size,
        args.grad_accum,
        args.lora_rank,
        args.lora_alpha,
        args.eval_every,
        args.resume_from,
        args.gradient_checkpointing,
        args.warmup_steps,
        args.lr,
        args.action_loss_delta_scale,
        args.vlm_lora,
        args.train_expert_only,
        args.train_dir,
        args.dataset_id,
        weight_decay=args.weight_decay,
    )
    if args.resume_from is None:
        run_preflight(
            cfg,
            args.output_dir,
            norm_stats_path,
            transition_weight=args.transition_weight,
            state_noise_std=args.state_noise_std,
            audit_lora_on_cpu=not args.skip_cpu_lora_audit,
            eval_dir=args.eval_dir,
        )
    if not args.check_only:
        run_train(
            cfg,
            args.output_dir,
            norm_stats_path,
            args.steps,
            args.eval_every,
            args.save_every,
            state_noise_std=args.state_noise_std,
            transition_weight=args.transition_weight,
            resume_from=args.resume_from,
            eval_dir=args.eval_dir,
        )


if __name__ == "__main__":
    main()
