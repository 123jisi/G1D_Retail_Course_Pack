"""Pi0.5 Delta-Joint V2.1 LoRA inference adapter with native Real-Time Chunking (RTC).

Contract (matching pi05_delta_joint_v21_right_hand):
- Input state: 26D = raw77[0:14] (14D measured arm joints) + raw77[26:38] (12D Revo2 hands).
- Input images: 3 RGB cameras (head_left, left_wrist, right_wrist) with explicit wrist swap.
- Model output: 28D H30 chunk (14D relative arm delta -> absolute arm14, 12D hands, 2D chassis).
- RTC: Rebases previous chunk's leftover absolute targets into the current observation's
  relative frame (a_prev[shift:, :14] - q_cur[:14]), normalizes with exact quantile stats,
  and applies LeRobot PI05 RTCProcessor prefix guidance during flow denoising.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import default_collate

from g1d.ee_controller import G1DKinematics, PROTOCOL, vector
from g1d.joint_temporal import smooth_arm14_chunk

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = 'pi05-g1d-delta-joint-v21'
ACTION_REPRESENTATION = 'delta_joint_arm14_abs_hand12_chassis2'
CONTROL_MODE = 'direct_joint_arm14'
SOURCE = 'pi05_delta_joint_v21_right_hand'
DEFAULT_TASK_PROMPT = 'pick up tea with the right hand'
DEFAULT_RUN_DIR = ROOT / 'trained_model/run_dir'
DEFAULT_BASE_MODEL = ROOT / 'trained_model/base_model'

STATE_JOINT_INDICES = tuple(list(range(0, 14)) + list(range(26, 38)))  # 26D
STATE_JOINT_INDICES_28D = tuple(list(range(0, 14)) + list(range(26, 38)) + [75, 76])  # 28D (+chassis vx, wz)
LEFT_HAND_IDLE_POSE = np.array([0.0, 0.7, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
MOBILE_LOW = np.array([-0.3, -0.6, 0.0], dtype=np.float64)
MOBILE_HIGH = np.array([0.3, 0.6, 0.0], dtype=np.float64)

THREE_CAMERA_KEYS = ('head_left', 'left_wrist', 'right_wrist')
IMAGE_ROLES = dict(zip(THREE_CAMERA_KEYS, ('head_left', 'cam_wrist_left', 'cam_wrist_right')))
LEROBOT_CAMERAS = tuple(f'observation.images.{key}' for key in THREE_CAMERA_KEYS)

CHUNK_SIZE = 30
STATE_DIM = 26
ACTION_DIM = 28
EXPECTED_RELATIVE_MASK = [True] * 14 + [False] * 14


def ensure_lerobot_importable(lerobot_src: str | Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if lerobot_src:
        candidates.append(Path(lerobot_src))
    env_src = os.environ.get('LEROBOT_SRC')
    if env_src:
        candidates.append(Path(env_src))
    candidates.append(ROOT / 'third_party/lerobot/src')
    candidates.append(ROOT / 'third_party/lerobot/src')
    for path in candidates:
        if (path / 'lerobot').is_dir():
            resolved = str(path.resolve())
            if resolved not in sys.path:
                sys.path.insert(0, resolved)
            return path.resolve()
    return None


def _numeric_step_dirs(parent: Path) -> list[tuple[int, Path]]:
    if not parent.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for item in parent.iterdir():
        if item.is_dir() and item.name.isdigit():
            found.append((int(item.name), item))
    return sorted(found, key=lambda pair: pair[0])


def _resolve_pointer_meta(meta_path: Path, run: Path) -> Path | None:
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        candidates: list[Path] = []
        if meta.get('rel_path'):
            candidates.append(run / str(meta['rel_path']))
        for key in ('pretrained_model', 'checkpoint_dir', 'path', 'adapter_path'):
            val = meta.get(key)
            if val:
                rp = Path(str(val))
                candidates.append(rp)
                if rp.parent.name in ('checkpoints', 'best_weights'):
                    candidates.append(run / rp.parent.name / rp.name)
                elif rp.name == 'pretrained_model' and rp.parent.parent.name in ('checkpoints', 'best_weights'):
                    candidates.append(run / rp.parent.parent.name / rp.parent.name)
        for cand in candidates:
            if cand.is_file() and cand.name == 'adapter_model.safetensors':
                return cand.resolve()
            for sub in (cand / 'pretrained_model/adapter_model.safetensors', cand / 'adapter_model.safetensors'):
                if sub.is_file():
                    return sub.resolve()
        step_val = meta.get('step')
        if step_val is not None:
            return resolve_default_checkpoint(run, str(int(step_val)))
    except Exception:
        return None
    return None


def resolve_default_checkpoint(run_dir: Path = DEFAULT_RUN_DIR, selector: str = 'latest') -> Path:
    run = run_dir.expanduser().resolve(strict=True)
    sel = (selector or 'latest').strip().lower()
    if sel.isdigit():
        step_name = f'{int(sel):06d}'
        for cand in (
            run / 'checkpoints' / step_name / 'pretrained_model' / 'adapter_model.safetensors',
            run / 'best_weights' / step_name / 'pretrained_model' / 'adapter_model.safetensors',
            run / 'best_weights' / step_name / 'adapter_model.safetensors',
            run / 'checkpoints' / step_name / 'adapter_model.safetensors',
        ):
            if cand.is_file():
                return cand.resolve()
        raise FileNotFoundError(f'Checkpoint step {step_name} not found under {run}')

    if sel == 'best':
        found = _resolve_pointer_meta(run / 'best.json', run)
        if found is not None:
            return found
        for _step, d in reversed(_numeric_step_dirs(run / 'best_weights')):
            for cand in (d / 'adapter_model.safetensors', d / 'pretrained_model/adapter_model.safetensors'):
                if cand.is_file():
                    return cand.resolve()

    found_latest = _resolve_pointer_meta(run / 'checkpoints/latest.json', run)
    if found_latest is not None:
        return found_latest

    for _step, d in reversed(_numeric_step_dirs(run / 'checkpoints')):
        for cand in (d / 'pretrained_model/adapter_model.safetensors', d / 'adapter_model.safetensors'):
            if cand.is_file():
                return cand.resolve()
    raise FileNotFoundError(f'No valid Pi0.5 LoRA checkpoint found under {run}')


def resolve_lora_dir(checkpoint: str | Path) -> tuple[Path, Path]:
    raw = str(checkpoint).strip()
    if raw.lower() in ('auto', 'latest', 'best') or raw.isdigit():
        env_run = os.environ.get('PI05_RUN_DIR', '').strip()
        active_run = Path(env_run) if env_run and Path(env_run).expanduser().is_dir() else DEFAULT_RUN_DIR
        weight = resolve_default_checkpoint(active_run, 'latest' if raw.lower() == 'auto' else raw)
        return weight.parent, weight

    target = Path(checkpoint).expanduser().resolve(strict=True)
    if target.is_dir():
        for cand in (target / 'adapter_model.safetensors', target / 'pretrained_model/adapter_model.safetensors'):
            if cand.is_file():
                return cand.parent, cand
        raise FileNotFoundError(f'Missing adapter_model.safetensors in {target}')
    if target.name != 'adapter_model.safetensors' and not (target.parent / 'adapter_config.json').is_file():
        raise ValueError(
            f'Pi0.5 checkpoint must be adapter_model.safetensors (or LoRA dir with adapter_config.json), got {target}'
        )
    return target.parent, target


def infer_checkpoint_step(lora_dir: Path) -> int | None:
    for part in reversed(lora_dir.parts):
        if re.fullmatch(r'\d{4,8}', part):
            return int(part)
    return None


def resolve_base_model_dir(lora_dir: Path, base_model_dir: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if base_model_dir:
        candidates.append(Path(base_model_dir))
    for key in ('PI05_BASE_MODEL_DIR', 'PI05_BASE_MODEL_DIR'):
        val = os.environ.get(key)
        if val:
            candidates.append(Path(val))
    candidates.extend([
        DEFAULT_BASE_MODEL,
        lora_dir.parent / 'base_model',
    ])
    adapter_cfg_path = lora_dir / 'adapter_config.json'
    if adapter_cfg_path.is_file():
        recorded = json.loads(adapter_cfg_path.read_text(encoding='utf-8')).get('base_model_name_or_path')
        if recorded:
            candidates.append(Path(recorded))
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve(strict=True)
        except FileNotFoundError:
            continue
        if (resolved / 'model.safetensors').is_file() and (resolved / 'config.json').is_file():
            return resolved
    raise FileNotFoundError(
        'Cannot locate Pi0.5 base model directory (need config.json and model.safetensors).'
    )


def resolve_norm_stats_path(lora_dir: Path) -> Path:
    for candidate in (
        Path(os.environ['PI05_NORM_STATS']) if os.environ.get('PI05_NORM_STATS') else None,
        lora_dir / 'norm_stats.json',
        lora_dir.parent / 'norm_stats.json',
        lora_dir.parent.parent / 'norm_stats.json',
        lora_dir.parent.parent.parent / 'norm_stats.json',
        ROOT / 'trained_model/norm_stats.json',
    ):
        if candidate is not None and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f'Missing norm_stats.json near {lora_dir}')


def resolve_norm_metadata_path(lora_dir: Path) -> Path | None:
    for candidate in (
        lora_dir / 'norm_metadata.json',
        lora_dir.parent / 'norm_metadata.json',
        lora_dir.parent.parent / 'norm_metadata.json',
        lora_dir.parent.parent.parent / 'norm_metadata.json',
        ROOT / 'trained_model/norm_metadata.json',
    ):
        if candidate is not None and candidate.is_file():
            return candidate.resolve()
    return None


def extract_joint_state26(state77: np.ndarray, *, state_dim: int = STATE_DIM) -> tuple[np.ndarray, np.ndarray]:
    state = vector(state77, (77,), 'measured state77').astype(np.float32, copy=True)
    indices = STATE_JOINT_INDICES_28D if state_dim == 28 else STATE_JOINT_INDICES
    model_state = state[list(indices)].astype(np.float32)
    if model_state.shape != (state_dim,) or not np.isfinite(model_state).all():
        raise ValueError(f'nonfinite {state_dim}D Delta-Joint model state')
    return state, model_state


def inspect_state26_ood(
    state26: np.ndarray,
    state_q01: np.ndarray,
    state_q99: np.ndarray,
    state_names: list[str] | tuple[str, ...],
    *,
    norm_threshold: float = 1.05,
) -> list[dict]:
    dim = int(len(state_q01))
    s = vector(state26, (dim,), f'state{dim}')
    q01 = np.asarray(state_q01, dtype=np.float64)
    q99 = np.asarray(state_q99, dtype=np.float64)
    span = q99 - q01
    issues: list[dict] = []
    for idx in range(dim):
        if span[idx] <= 1e-8:
            continue
        norm_val = 2.0 * (float(s[idx]) - float(q01[idx])) / float(span[idx]) - 1.0
        if abs(norm_val) > norm_threshold:
            issues.append(
                dict(
                    index=idx,
                    name=str(state_names[idx]) if idx < len(state_names) else f's_{idx}',
                    value=round(float(s[idx]), 4),
                    norm=round(float(norm_val), 2),
                    q01=round(float(q01[idx]), 4),
                    q99=round(float(q99[idx]), 4),
                )
            )
    return issues


def build_rtc_leftover_norm(
    prev_physical28: np.ndarray,
    shift_frames: int,
    current_arm14: np.ndarray,
    action_q01: np.ndarray,
    action_q99: np.ndarray,
) -> np.ndarray | None:
    """Rebase previous absolute H30 chunk into current relative delta frame and normalize to [-1, 1]."""
    if shift_frames <= 0 or shift_frames >= CHUNK_SIZE - 2:
        return None
    leftover = np.asarray(prev_physical28[shift_frames:], dtype=np.float64).copy()  # (L, 28)
    leftover[:, :14] -= np.asarray(current_arm14, dtype=np.float64)[None, :]
    q01 = np.asarray(action_q01, dtype=np.float64)
    q99 = np.asarray(action_q99, dtype=np.float64)
    span = np.maximum(q99 - q01, 1e-8)
    norm = 2.0 * (leftover - q01[None, :]) / span[None, :] - 1.0
    # Clip extreme outliers so RTC guidance never explodes on rare state jumps
    return np.clip(norm, -2.0, 2.0).astype(np.float32)


def decode_delta_joint_action28(
    physical28: np.ndarray,
    state77: np.ndarray,
    kin: G1DKinematics,
    *,
    execution_horizon: int = 10,
    lock_left_arm: bool = True,
    lock_left_hand: bool = True,
    lock_chassis: bool = True,
    chunk_smooth_passes: int = 2,
    hand_warn_margin: float = 0.05,
    delta_warn_rad: float = 0.80,
) -> dict:
    actions = vector(physical28, (CHUNK_SIZE, ACTION_DIM), 'Pi0.5 physical28 action chunk').astype(np.float64)
    state = vector(state77, (77,), 'model state77').astype(np.float64)
    measured_arm14 = state[:14].copy()

    raw_arm14 = actions[:, :14].copy()
    if chunk_smooth_passes > 0:
        raw_arm14 = smooth_arm14_chunk(raw_arm14, passes=chunk_smooth_passes)
    arm14 = np.clip(raw_arm14, kin.lower[None, :], kin.upper[None, :])
    warnings: list[str] = []

    if lock_left_arm:
        arm14[:, :7] = measured_arm14[:7]

    active_raw_arm = raw_arm14[:, 7:] if lock_left_arm else raw_arm14
    active_arm = arm14[:, 7:] if lock_left_arm else arm14
    arm_clip_count = int(np.count_nonzero(active_raw_arm != active_arm))
    if arm_clip_count:
        warnings.append(f'{arm_clip_count} predicted arm joint targets clipped to URDF bounds')

    delta_arm14 = arm14 - measured_arm14[None, :]
    exec_n = max(1, min(CHUNK_SIZE, int(execution_horizon)))
    active_delta = delta_arm14[:exec_n, 7:] if lock_left_arm else delta_arm14[:exec_n, :]
    max_exec_delta = float(np.max(np.abs(active_delta)))
    if max_exec_delta > float(delta_warn_rad):
        warnings.append(
            f'large predicted arm delta within exec horizon {exec_n}: max|dq|={max_exec_delta:.3f} rad (> {delta_warn_rad:g} rad)'
        )

    raw_hands = actions[:, 14:26].copy()
    hands = np.clip(raw_hands, 0.0, 1.0)
    if lock_left_hand:
        hands[:, :6] = LEFT_HAND_IDLE_POSE

    active_raw_hands = raw_hands[:, 6:] if lock_left_hand else raw_hands
    active_hands = hands[:, 6:] if lock_left_hand else hands
    hand_clip_count = int(np.count_nonzero(active_raw_hands != active_hands))
    significant_hand_clip = int(
        np.count_nonzero((active_raw_hands < -float(hand_warn_margin)) | (active_raw_hands > 1.0 + float(hand_warn_margin)))
    )
    if significant_hand_clip:
        warnings.append(
            f'{significant_hand_clip} predicted right-hand axes exceeded [-{hand_warn_margin:g}, {1.0 + hand_warn_margin:g}] '
            f'(raw=[{float(active_raw_hands.min()):+.3f}, {float(active_raw_hands.max()):+.3f}], clipped to 0..1)'
        )

    raw_mobile = np.zeros((CHUNK_SIZE, 3), dtype=np.float64)
    raw_mobile[:, 0] = actions[:, 26]
    raw_mobile[:, 1] = actions[:, 27]
    raw_mobile[:, 2] = 0.0
    if lock_chassis:
        mobile = np.zeros((CHUNK_SIZE, 3), dtype=np.float64)
    else:
        mobile = np.clip(raw_mobile, MOBILE_LOW, MOBILE_HIGH)
        if np.any(mobile[:, :2] != raw_mobile[:, :2]):
            warnings.append('chassis velocity output clipped to safety bounds')

    poses = np.stack([kin.poses(arm14[t]) for t in range(CHUNK_SIZE)], axis=0)

    return dict(
        protocol=PROTOCOL,
        control_mode=CONTROL_MODE,
        frame='torso_link',
        source_hz=30.0,
        action_horizon=CHUNK_SIZE,
        execution_horizon=int(execution_horizon),
        arm14=arm14.astype(np.float64),
        delta_arm14=delta_arm14.astype(np.float32),
        poses=poses.astype(np.float64),
        hands=hands.astype(np.float64),
        mobile=mobile.astype(np.float64),
        raw_mobile=raw_mobile.astype(np.float64),
        physical28=actions.astype(np.float32),
        measured_arm14=measured_arm14.astype(np.float64),
        model_state77=state.astype(np.float32),
        warnings=warnings,
        arm_clip_count=arm_clip_count,
        hand_clip_count=hand_clip_count,
        max_exec_delta_rad=round(max_exec_delta, 4),
        left_arm_locked=bool(lock_left_arm),
        left_hand_locked=bool(lock_left_hand),
        chassis_locked=bool(lock_chassis),
        lift_velocity_locked=True,
        model_id=MODEL_ID,
    )


def _image_hwc_to_chw_float(rgb: np.ndarray, key: str) -> torch.Tensor:
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f'requires actual HWC uint8 RGB: {key}, got shape={arr.shape} dtype={arr.dtype}')
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float() / 255.0


def _build_ds_meta(norm_stats_path: Path, state_names: list[str], action_names: list[str]) -> SimpleNamespace:
    raw = json.loads(norm_stats_path.read_text(encoding='utf-8'))['norm_stats']
    stats = {
        'observation.state': {k: np.asarray(v, dtype=np.float32) for k, v in raw['state'].items()},
        'action': {k: np.asarray(v, dtype=np.float32) for k, v in raw['actions'].items()},
    }
    for cam in LEROBOT_CAMERAS:
        stats[cam] = {
            'min': np.zeros((3, 1, 1), dtype=np.float32),
            'max': np.ones((3, 1, 1), dtype=np.float32),
            'mean': np.full((3, 1, 1), 0.5, dtype=np.float32),
            'std': np.full((3, 1, 1), 0.25, dtype=np.float32),
        }
    features = {
        cam: {'dtype': 'video', 'shape': [480, 640, 3], 'names': ['height', 'width', 'channel']}
        for cam in LEROBOT_CAMERAS
    }
    state_dim = int(stats['observation.state']['q01'].shape[0])
    action_dim = int(stats['action']['q01'].shape[0])
    features['observation.state'] = {'dtype': 'float32', 'shape': [state_dim], 'names': list(state_names)}
    features['action'] = {'dtype': 'float32', 'shape': [action_dim], 'names': list(action_names)}
    return SimpleNamespace(
        features=features,
        stats=stats,
        camera_keys=list(LEROBOT_CAMERAS),
        fps=30,
        robot_type='unitree_g1d_brainco_revo2_touch',
        info={'fps': 30},
    )


def _stage_portable_lora_dir(lora_dir: Path, base_model_dir: Path, tokenizer_dir: Path, device: str) -> tempfile.TemporaryDirectory:
    tmp = tempfile.TemporaryDirectory(prefix='pi05_g1d_v21_lora_')
    stage = Path(tmp.name)
    for item in lora_dir.iterdir():
        dst = stage / item.name
        if item.name in ('adapter_config.json', 'policy_preprocessor.json', 'config.json'):
            shutil.copy2(item, dst)
        else:
            os.symlink(item.resolve(), dst)

    adapter_cfg_path = stage / 'adapter_config.json'
    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding='utf-8'))
    adapter_cfg['base_model_name_or_path'] = str(base_model_dir)
    adapter_cfg_path.write_text(json.dumps(adapter_cfg, indent=2) + '\n', encoding='utf-8')

    cfg_path = stage / 'config.json'
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
        cfg['pretrained_path'] = str(base_model_dir)
        cfg['tokenizer_name'] = str(tokenizer_dir)
        cfg['device'] = device
        cfg_path.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')

    prep_path = stage / 'policy_preprocessor.json'
    if prep_path.is_file():
        prep = json.loads(prep_path.read_text(encoding='utf-8'))
        for step in prep.get('steps', []):
            name = step.get('registry_name')
            if name == 'tokenizer_processor':
                step.setdefault('config', {})['tokenizer_name'] = str(tokenizer_dir)
            elif name == 'device_processor':
                step.setdefault('config', {})['device'] = device
        prep_path.write_text(json.dumps(prep, indent=2) + '\n', encoding='utf-8')

    return tmp


class Policy:
    def __init__(
        self,
        checkpoint: str | Path = 'latest',
        *,
        three_camera: bool = True,
        base_model_dir: str | Path | None = None,
        device: str | None = None,
        lerobot_src: str | Path | None = None,
        denoising_steps: int | None = None,
        execution_horizon: int = 10,
        swap_wrist_cameras: bool = True,
        lock_left_arm: bool = True,
        lock_left_hand: bool = True,
        lock_chassis: bool = True,
        enable_rtc: bool = True,
        rtc_max_guidance_weight: float = 5.0,
        rtc_schedule: str = 'EXP',
        chunk_smooth_passes: int = 2,
    ):
        if not three_camera:
            raise ValueError('G1-D Pi0.5 Delta-Joint V2.1 model requires 3 cameras')
        self.image_keys = THREE_CAMERA_KEYS
        self.swap_wrist_cameras = bool(swap_wrist_cameras)
        self.lock_left_arm = bool(lock_left_arm)
        self.lock_left_hand = bool(lock_left_hand)
        self.lock_chassis = bool(lock_chassis)
        self.enable_rtc = bool(enable_rtc)
        self.rtc_max_guidance_weight = float(rtc_max_guidance_weight)
        self.rtc_schedule = str(rtc_schedule).upper()
        self.chunk_smooth_passes = int(chunk_smooth_passes)

        self.lora_dir, self.checkpoint = resolve_lora_dir(checkpoint)
        self.checkpoint_step = infer_checkpoint_step(self.lora_dir)
        self.base_model_dir = resolve_base_model_dir(self.lora_dir, base_model_dir)
        self.tokenizer_dir = Path(
            os.environ.get('PI05_TOKENIZER_PATH')
            or os.environ.get('PI05_TOKENIZER_PATH')
            or str(self.base_model_dir / 'tokenizer')
        ).expanduser().resolve(strict=True)
        self.norm_stats_path = resolve_norm_stats_path(self.lora_dir)
        self.norm_stats_sha256 = hashlib.sha256(self.norm_stats_path.read_bytes()).hexdigest()

        norm_raw = json.loads(self.norm_stats_path.read_text(encoding='utf-8'))['norm_stats']
        self.state_q01 = np.asarray(norm_raw['state']['q01'], dtype=np.float64)
        self.state_q99 = np.asarray(norm_raw['state']['q99'], dtype=np.float64)
        self.action_q01 = np.asarray(norm_raw['actions']['q01'], dtype=np.float64)
        self.action_q99 = np.asarray(norm_raw['actions']['q99'], dtype=np.float64)
        if self.state_q01.shape not in ((26,), (28,)) or self.action_q01.shape != (ACTION_DIM,):
            raise ValueError(f'norm_stats dim mismatch: state={self.state_q01.shape}, action={self.action_q01.shape}')
        self.state_dim = int(self.state_q01.shape[0])

        meta_path = resolve_norm_metadata_path(self.lora_dir)
        if meta_path is not None:
            meta_raw = json.loads(meta_path.read_text(encoding='utf-8'))
            self.state_names = list(meta_raw.get('state_names') or meta_raw.get('audit', {}).get('state', {}).get('names', []))
            self.action_names = list(meta_raw.get('audit', {}).get('actions', {}).get('names', []))
        else:
            self.state_names = [f's_{i}' for i in range(self.state_dim)]
            self.action_names = [f'a_{i}' for i in range(ACTION_DIM)]

        self.statistics_source = os.environ.get('PI05_STATISTICS_SOURCE', SOURCE)
        self.device = device or os.environ.get('PI05_DEVICE') or os.environ.get('PI05_DEVICE', 'cuda')
        self.execution_horizon = int(execution_horizon)

        ensure_lerobot_importable(lerobot_src)
        import lerobot.scripts.lerobot_train as _lt  # noqa: F401
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.configs.types import RTCAttentionSchedule
        from lerobot.policies.factory import make_policy, make_pre_post_processors
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        from lerobot.policies.rtc.modeling_rtc import RTCProcessor
        from lerobot.processor.relative_action_processor import (
            AbsoluteActionsProcessorStep,
            RelativeActionsProcessorStep,
        )

        self._stage_tmp = _stage_portable_lora_dir(
            self.lora_dir, self.base_model_dir, self.tokenizer_dir, self.device
        )
        stage_dir = Path(self._stage_tmp.name)
        ds_meta = _build_ds_meta(self.norm_stats_path, self.state_names, self.action_names)
        cfg = PreTrainedConfig.from_pretrained(str(stage_dir))
        cfg.device = self.device
        cfg.pretrained_path = str(stage_dir)
        cfg.tokenizer_name = str(self.tokenizer_dir)
        if denoising_steps is not None:
            cfg.num_inference_steps = int(denoising_steps)
        self.denoising_steps = int(getattr(cfg, 'num_inference_steps', 5))

        if self.enable_rtc:
            sched = RTCAttentionSchedule[self.rtc_schedule]
            cfg.rtc_config = RTCConfig(
                enabled=True,
                prefix_attention_schedule=sched,
                max_guidance_weight=self.rtc_max_guidance_weight,
                execution_horizon=self.execution_horizon,
            )

        adapter_cfg = json.loads((self.lora_dir / 'adapter_config.json').read_text(encoding='utf-8'))
        self.lora_r = int(adapter_cfg.get('r', 0))
        self.lora_alpha = float(adapter_cfg.get('lora_alpha', 0.0))

        self.model = make_policy(cfg=cfg, ds_meta=ds_meta)
        # Ensure RTCProcessor is attached to both policy and inner PI05Pytorch model (PEFT wrapper safe)
        if self.enable_rtc:
            rtc_proc = RTCProcessor(cfg.rtc_config)
            self.model.config.rtc_config = cfg.rtc_config
            self.model.rtc_processor = rtc_proc
            inner = getattr(self.model, 'model', None)
            if inner is not None:
                if hasattr(inner, 'config'):
                    inner.config.rtc_config = cfg.rtc_config
                inner.rtc_processor = rtc_proc
                base_mod = getattr(inner, 'base_model', None)
                if base_mod is not None:
                    sub = getattr(base_mod, 'model', base_mod)
                    if hasattr(sub, 'config'):
                        sub.config.rtc_config = cfg.rtc_config
                    sub.rtc_processor = rtc_proc
        self.model.eval()
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=str(stage_dir))

        rel_steps = [s for s in self.pre.steps if isinstance(s, RelativeActionsProcessorStep)]
        abs_steps = [s for s in self.post.steps if isinstance(s, AbsoluteActionsProcessorStep)]
        if len(rel_steps) != 1 or len(abs_steps) != 1:
            raise RuntimeError(
                f'Expected 1 RelativeActionsProcessorStep and 1 AbsoluteActionsProcessorStep, '
                f'got rel={len(rel_steps)}, abs={len(abs_steps)}'
            )
        rel_step, abs_step = rel_steps[0], abs_steps[0]
        if not rel_step.enabled or not abs_step.enabled:
            raise RuntimeError('Delta-Joint checkpoint requires enabled relative/absolute action processors')
        if abs_step.relative_step is not rel_step:
            abs_step.relative_step = rel_step
        mask = rel_step._build_mask(ACTION_DIM)
        if mask != EXPECTED_RELATIVE_MASK:
            raise RuntimeError(f'Delta-Joint relative mask mismatch: got {mask}, expected {EXPECTED_RELATIVE_MASK}')

        self.kin = G1DKinematics(
            urdf=os.environ.get('PI05_ROBOT_URDF', str(ROOT / 'assets/g1_d.urdf')),
            training_urdf=os.environ.get('PI05_TRAINING_URDF', str(ROOT / 'assets/training_g1.urdf')),
        )
        self._rtc_prev_obs_at: float | None = None
        self._rtc_prev_physical28: np.ndarray | None = None
        self._rtc_ema_infer_s: float = 0.22

    def reset_rtc(self) -> None:
        self._rtc_prev_obs_at = None
        self._rtc_prev_physical28 = None

    def close(self) -> None:
        tmp = getattr(self, '_stage_tmp', None)
        if tmp is not None:
            tmp.cleanup()
            self._stage_tmp = None

    def infer(
        self,
        obs: dict,
        *,
        left_wrist_placeholder: bool = False,
        right_only: bool = False,
        controller_packet: bool = False,
        memory_session=None,
        task_plan=None,
    ) -> dict:
        del memory_session, task_plan
        if right_only and left_wrist_placeholder:
            raise ValueError('right-only and placeholder modes are mutually exclusive')

        state77, state26 = extract_joint_state26(obs['state'], state_dim=self.state_dim)
        ood_issues = inspect_state26_ood(state26, self.state_q01, self.state_q99, self.state_names)
        prompt = str(obs.get('prompt') or DEFAULT_TASK_PROMPT)
        sample = {
            'observation.state': torch.from_numpy(state26),
            'task': prompt,
        }
        images = obs.get('images') or {}
        wrist_source = (
            {'head_left': 'head_left', 'left_wrist': 'right_wrist', 'right_wrist': 'left_wrist'}
            if self.swap_wrist_cameras
            else {'head_left': 'head_left', 'left_wrist': 'left_wrist', 'right_wrist': 'right_wrist'}
        )
        for model_key in THREE_CAMERA_KEYS:
            lerobot_key = f'observation.images.{model_key}'
            src_key = wrist_source[model_key]
            if model_key == 'left_wrist' and left_wrist_placeholder:
                rgb = np.zeros((480, 640, 3), dtype=np.uint8)
            else:
                if src_key not in images or images[src_key] is None:
                    raise ValueError(f'Missing required camera stream: {src_key} (mapped to {model_key})')
                rgb = images[src_key]
            sample[lerobot_key] = _image_hwc_to_chw_float(rgb, f'{src_key}->{model_key}')

        obs_at = obs.get('observed_at')
        req_id = obs.get('request_id')
        if obs.get('reset_rtc') or req_id == 0:
            self.reset_rtc()

        rtc_kwargs: dict = {}
        rtc_applied = False
        rtc_shift_frames = 0
        rtc_delay_frames = 0
        if self.enable_rtc and self._rtc_prev_physical28 is not None and obs_at is not None and self._rtc_prev_obs_at is not None:
            dt_obs = float(obs_at) - float(self._rtc_prev_obs_at)
            if 0.02 < dt_obs < 1.2:
                rtc_shift_frames = int(round(dt_obs * 30.0))
                leftover_norm = build_rtc_leftover_norm(
                    self._rtc_prev_physical28,
                    rtc_shift_frames,
                    state26[:14],
                    self.action_q01,
                    self.action_q99,
                )
                if leftover_norm is not None:
                    rtc_delay_frames = int(np.clip(round(self._rtc_ema_infer_s * 30.0), 1, min(12, len(leftover_norm) - 1)))
                    rtc_kwargs = dict(
                        prev_chunk_left_over=torch.from_numpy(leftover_norm).to(device=self.device, dtype=torch.float32),
                        inference_delay=rtc_delay_frames,
                        execution_horizon=self.execution_horizon,
                    )
                    rtc_applied = True
            elif dt_obs >= 1.2 or dt_obs <= 0.0:
                self.reset_rtc()

        batch = default_collate([sample])
        t_infer_0 = time.monotonic()
        # Use torch.no_grad() (NOT inference_mode) so RTCProcessor's internal enable_grad() works cleanly.
        with torch.no_grad():
            proc = self.pre(batch)
            pred_norm = self.model.predict_action_chunk(proc, **rtc_kwargs)
            pred = self.post(pred_norm)
            if isinstance(pred, dict):
                pred = pred['action']
        infer_s = time.monotonic() - t_infer_0
        self._rtc_ema_infer_s = 0.7 * self._rtc_ema_infer_s + 0.3 * infer_s

        physical28 = pred[0, :CHUNK_SIZE, :ACTION_DIM].float().cpu().numpy()
        if self.enable_rtc and obs_at is not None:
            self._rtc_prev_obs_at = float(obs_at)
            self._rtc_prev_physical28 = physical28.copy()

        result = decode_delta_joint_action28(
            physical28,
            state77,
            self.kin,
            execution_horizon=self.execution_horizon,
            lock_left_arm=self.lock_left_arm or right_only,
            lock_left_hand=self.lock_left_hand,
            lock_chassis=self.lock_chassis,
            chunk_smooth_passes=self.chunk_smooth_passes,
        )
        if ood_issues:
            summary = '; '.join(
                f"{item['name']}={item['value']:+.4f} (norm={item['norm']:+.1f}, train=[{item['q01']:+.4f},{item['q99']:+.4f}])"
                for item in ood_issues
            )
            result['warnings'].append('OOD state26: ' + summary)
        result['ood_state_issues'] = ood_issues
        result['swap_wrist_cameras'] = self.swap_wrist_cameras
        result['rtc_applied'] = rtc_applied
        result['rtc_shift_frames'] = rtc_shift_frames
        result['rtc_delay_frames'] = rtc_delay_frames
        result['model_state26'] = state26
        return result
