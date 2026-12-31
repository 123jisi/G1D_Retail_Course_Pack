"""Immutable tactile feature contract shared by dataset and live inference.

The raw BrainCo payload is retained separately.  This module only defines the
54D compact representation that is admitted into the 127D GR00T policy state.
"""

from __future__ import annotations

from typing import Any

import numpy as np

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
RAW_TACTILE_DIM_PER_HAND = 60
COMPACT_TACTILE_DIM = 54
POLICY_BASE_STATE_DIM = 73
POLICY_STATE_DIM = POLICY_BASE_STATE_DIM + COMPACT_TACTILE_DIM


def compact_feature_names() -> tuple[str, ...]:
    names: list[str] = []
    for side in ("left", "right"):
        for finger in FINGER_NAMES:
            names.extend(
                (
                    f"{side}.{finger}.normal_force_l2",
                    f"{side}.{finger}.tangential_force_l2",
                    f"{side}.{finger}.self_proximity_max",
                    f"{side}.{finger}.mutual_proximity",
                )
            )
    names.extend(("tactile_valid.left", "tactile_valid.right"))
    names.extend(("tactile_age_ms.left", "tactile_age_ms.right"))
    names.extend(f"tactile_status.left.{finger}" for finger in FINGER_NAMES)
    names.extend(f"tactile_status.right.{finger}" for finger in FINGER_NAMES)
    if len(names) != COMPACT_TACTILE_DIM:
        raise AssertionError(f"compact tactile contract is {len(names)}D")
    return tuple(names)


COMPACT_FEATURE_NAMES = compact_feature_names()


def _array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite {shape}, got {result.shape}")
    return result


def compact_tactile(
    left_raw: Any,
    right_raw: Any,
    valid: Any,
    age_ms: Any,
    left_status: Any,
    right_status: Any,
) -> np.ndarray:
    """Build the exact 54D policy feature without altering raw observables."""
    raw_by_side = (
        _array(left_raw, (RAW_TACTILE_DIM_PER_HAND,), "left raw tactile"),
        _array(right_raw, (RAW_TACTILE_DIM_PER_HAND,), "right raw tactile"),
    )
    valid_values = _array(valid, (2,), "tactile valid")
    ages = _array(age_ms, (2,), "tactile age_ms")
    statuses = (
        _array(left_status, (5,), "left tactile status"),
        _array(right_status, (5,), "right tactile status"),
    )
    # Interleave the four features for each finger, rather than group by type.
    hands = []
    for raw in raw_by_side:
        fingers = raw.reshape(5, 12)
        hands.append(
            np.stack(
                (
                    np.linalg.norm(fingers[:, 0:3], axis=1),
                    np.linalg.norm(fingers[:, 3:6], axis=1),
                    np.max(fingers[:, 9:11], axis=1),
                    fingers[:, 11],
                ),
                axis=1,
            ).reshape(-1)
        )
    result = np.concatenate((*hands, valid_values, ages, *statuses)).astype(np.float32)
    if result.shape != (COMPACT_TACTILE_DIM,) or not np.all(np.isfinite(result)):
        raise AssertionError(f"compact tactile contract failed: {result.shape}")
    return result


def policy_state_with_tactile(state77: Any, compact54: Any) -> np.ndarray:
    """Drop height/torso-qvel/chassis-qvel and append compact tactile.

    The first 73 values of the immutable 77D contract end at ``body.qpos``.
    No torso or chassis feature is ever passed to the policy.
    """
    state = _array(state77, (77,), "G1-D state")
    compact = _array(compact54, (COMPACT_TACTILE_DIM,), "compact tactile")
    result = np.concatenate((state[:POLICY_BASE_STATE_DIM], compact)).astype(np.float32)
    if result.shape != (POLICY_STATE_DIM,):
        raise AssertionError(f"tactile policy state must be {POLICY_STATE_DIM}D")
    return result
