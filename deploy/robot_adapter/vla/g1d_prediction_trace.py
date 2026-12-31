"""Capture one GR00T inference without mixing model and controller layers.

This module intentionally calls the same internal preprocessing, model forward,
and decode path as ``Gr00tPolicy._get_action`` once.  It never imports a robot
adapter or creates a DDS publisher.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from gr00t.policy.gr00t_policy import _rec_to_dtype
from gr00t.data.types import MessageType


@dataclass(frozen=True)
class PredictionLayers:
    """One inference's pre-clip tensor and decoded physical action."""

    normalized_full: np.ndarray
    normalized_valid: np.ndarray
    decoded_by_key: dict[str, np.ndarray]
    decoded_flat: np.ndarray
    valid_horizon: int


def flatten_decoded_action(policy: Any, decoded: dict[str, np.ndarray]) -> np.ndarray:
    """Flatten decoded action groups in the policy modality order."""
    values = []
    for key in policy.modality_configs["action"].modality_keys:
        value = np.asarray(decoded[key], dtype=np.float32)
        if value.ndim != 3 or value.shape[0] != 1:
            raise ValueError(f"decoded action {key!r} must be [1,H,D], got {value.shape}")
        values.append(value[0])
    result = np.concatenate(values, axis=-1)
    if not np.all(np.isfinite(result)):
        raise ValueError("decoded action contains non-finite values")
    return result.copy()


def capture_policy_prediction(policy: Any, observation: dict[str, Any]) -> PredictionLayers:
    """Run exactly one policy forward and retain normalized and decoded layers.

    ``Gr00tPolicy.get_action`` delegates to ``_get_action``.  This mirrors that
    method so the action-head tensor can be saved before percentile clipping in
    ``decode_action``.  Do not call ``policy.get_action`` in addition to this
    function: that would run a second diffusion sample and consume RNG.
    """
    unbatched = policy._unbatch_observation(observation)
    processed_inputs = []
    states = []
    for item in unbatched:
        step = policy._to_vla_step_data(item)
        states.append(step.states)
        processed_inputs.append(policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}]))
    collated = _rec_to_dtype(policy.collate_fn(processed_inputs), dtype=torch.bfloat16)
    with torch.inference_mode():
        model_pred = policy.model.get_action(**collated)
    normalized = model_pred["action_pred"].float().cpu().numpy().astype(np.float32, copy=True)
    if normalized.ndim != 3 or normalized.shape[0] != 1 or not np.all(np.isfinite(normalized)):
        raise ValueError(f"normalized action must be finite [1,H,D], got {normalized.shape}")
    state = {
        key: np.stack([sample[key] for sample in states], axis=0)
        for key in policy.modality_configs["state"].modality_keys
    }
    decoded = policy.processor.decode_action(normalized, policy.embodiment_tag, state)
    decoded_copy = {key: np.asarray(value, dtype=np.float32).copy() for key, value in decoded.items()}
    flat = flatten_decoded_action(policy, decoded_copy)
    valid_horizon = len(policy.modality_configs["action"].delta_indices)
    if flat.shape[0] != valid_horizon:
        raise ValueError(f"decoded horizon {flat.shape[0]} != configured horizon {valid_horizon}")
    if normalized.shape[1] < valid_horizon or normalized.shape[2] < flat.shape[1]:
        raise ValueError("normalized action tensor is smaller than decoded action contract")
    return PredictionLayers(
        normalized_full=normalized,
        normalized_valid=normalized[0, :valid_horizon, : flat.shape[1]].copy(),
        decoded_by_key=decoded_copy,
        decoded_flat=flat,
        valid_horizon=valid_horizon,
    )
