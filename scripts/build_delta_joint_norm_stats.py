#!/usr/bin/env python3
"""Build clean 26D-state / 28D-delta-joint-action norm_stats.json for G1-D Pi0.5 V2.

Design directly addresses all 5 failure modes observed on physical G1-D in V1 (ckpt 013260):
  1. Delta Joint Actions (14D relative arm joints) -> eliminates copy-state shortcut & 7-DOF IK elbow-flip.
  2. Drops torso.height / torso.qvel / waist / chassis_vel from state -> eliminates -50/-2.7 OOD & reverse lock-in.
  3. Drops torso.velocity & unexecutable base.* from action -> eliminates zero-variance lift noise.
  4. Uses clean [0, 1] physical spans for idle/constant hand dims -> eliminates left_ee.thumb_aux -13.2 OOD loop.
  5. Enforces >=0.20 rad floor on left-arm delta spans so stationary-arm noise is never amplified.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq

TRAIN_DIR = Path(os.environ.get("COURSE_TRAIN_DIR", "work/dataset/train"))
TEST_DIR = Path(os.environ.get("COURSE_EVAL_DIR", "work/dataset/val"))
DEFAULT_OUT = Path(os.environ.get("COURSE_RUN_DIR", "work/train_run"))

# Clean 26D state: 14D arm joints + 12D hand positions (no torso/waist/chassis_vel/tactile)
STATE_JOINT_INDICES = list(range(0, 14)) + list(range(26, 38))  # 26D
# Clean 28D action: 14D arm joints (DELTA) + 12D hands (ABS) + 2D chassis vx/vyaw (ABS)
ACTION_JOINT_INDICES = list(range(0, 14)) + list(range(26, 38)) + [42, 43]  # 28D
RELATIVE_MASK = [True] * 14 + [False] * 14
RELATIVE_EXCLUDE_JOINTS = ["ee.", "chassis."]
CHUNK_SIZE = 30

# Constant / idle hand indices within the 12D hand slice (indices 14..25 in both 26D state & 28D action):
# left_ee[0..5] (14..19) + right_ee.thumb_aux (21)
IDLE_HAND_LOCAL_INDICES = (14, 15, 16, 17, 18, 19, 21)
ACTIVE_RIGHT_HAND_LOCAL_INDICES = (20, 22, 23, 24, 25)
LEFT_ARM_LOCAL_INDICES = tuple(range(0, 7))


def now_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def compute_stats_block(arr: np.ndarray) -> dict[str, list[float]]:
    return {
        "mean": np.mean(arr, axis=0).astype(np.float64).tolist(),
        "std": np.maximum(np.std(arr, axis=0), 1e-6).astype(np.float64).tolist(),
        "q01": np.percentile(arr, 1, axis=0).astype(np.float64).tolist(),
        "q99": np.percentile(arr, 99, axis=0).astype(np.float64).tolist(),
        "min": np.min(arr, axis=0).astype(np.float64).tolist(),
        "max": np.max(arr, axis=0).astype(np.float64).tolist(),
    }


def extend_left_arm_delta_bounds(action_stats: dict[str, list[float]], min_span: float) -> list[dict]:
    if not np.isfinite(min_span) or min_span <= 0:
        raise ValueError(f"Invalid left-arm delta span: {min_span}")
    adjustments = []
    half_span = min_span / 2
    for idx in LEFT_ARM_LOCAL_INDICES:
        q01, q99 = action_stats["q01"][idx], action_stats["q99"][idx]
        lo, hi = min(q01, -half_span), max(q99, half_span)
        if (lo, hi) != (q01, q99):
            action_stats["q01"][idx], action_stats["q99"][idx] = lo, hi
            adjustments.append(
                {"target": "action_rel", "idx": idx, "rule": "left_arm_delta_min_span",
                 "old": [q01, q99], "new": [lo, hi]}
            )
    return adjustments


def apply_physical_protections(
    state_stats: dict[str, list[float]],
    action_stats: dict[str, list[float]],
    *,
    left_arm_min_span: float = 0.20,
    active_hand_min_span: float = 0.25,
    protect_narrow_channels: bool = False,
) -> dict:
    adjustments: list[dict] = []

    # 1. Left arm state (0..6): prevent narrow stationary span from exploding on small posture differences
    for idx in LEFT_ARM_LOCAL_INDICES:
        q01, q99 = state_stats["q01"][idx], state_stats["q99"][idx]
        if q99 - q01 < left_arm_min_span:
            mid = 0.5 * (q01 + q99)
            state_stats["q01"][idx] = mid - 0.5 * left_arm_min_span
            state_stats["q99"][idx] = mid + 0.5 * left_arm_min_span
            adjustments.append(
                {"target": "state", "idx": idx, "rule": "left_arm_min_span", "old": [q01, q99], "new": [state_stats["q01"][idx], state_stats["q99"][idx]]}
            )

    # 2. Left arm delta action (0..6): symmetric >=0.20 rad floor around 0
    adjustments.extend(extend_left_arm_delta_bounds(action_stats, left_arm_min_span))

    # 3. Idle/constant hand dims (left_ee[0..5] & right_ee.thumb_aux): clean physical [0.0, 1.0] in BOTH state & action
    for idx in IDLE_HAND_LOCAL_INDICES:
        for name, blk in (("state", state_stats), ("action_rel", action_stats)):
            old = [blk["q01"][idx], blk["q99"][idx]]
            blk["q01"][idx] = 0.0
            blk["q99"][idx] = 1.0
            blk["std"][idx] = max(blk["std"][idx], 0.25)
            adjustments.append({"target": name, "idx": idx, "rule": "idle_hand_physical_0_1", "old": old, "new": [0.0, 1.0]})

    # 4. Active right hand dims: anchor lower bound <= 0.0 and span >= 0.25
    for idx in ACTIVE_RIGHT_HAND_LOCAL_INDICES:
        for name, blk in (("state", state_stats), ("action_rel", action_stats)):
            q01, q99 = blk["q01"][idx], blk["q99"][idx]
            new_q01 = min(q01, 0.0)
            new_q99 = max(q99, new_q01 + active_hand_min_span)
            if new_q01 != q01 or new_q99 != q99:
                blk["q01"][idx] = new_q01
                blk["q99"][idx] = new_q99
                adjustments.append(
                    {"target": name, "idx": idx, "rule": "active_hand_min_span", "old": [q01, q99], "new": [new_q01, new_q99]}
                )

    if protect_narrow_channels:
        for target, block, indices in (
            ("state", state_stats, range(7, 14)),
            ("action_rel", action_stats, range(7, 14)),
            ("action_rel", action_stats, range(26, 28)),
        ):
            for idx in indices:
                q01, q99 = block["q01"][idx], block["q99"][idx]
                if q99 - q01 >= left_arm_min_span:
                    continue
                center = (q01 + q99) / 2 if target == "state" else 0.0
                lo = min(q01, center - left_arm_min_span / 2)
                hi = max(q99, center + left_arm_min_span / 2)
                block["q01"][idx], block["q99"][idx] = lo, hi
                adjustments.append(
                    {"target": target, "idx": idx, "rule": "narrow_channel_min_span", "old": [q01, q99], "new": [lo, hi]}
                )

    return {"adjustments_count": len(adjustments), "adjustments": adjustments}


def widen_quantile_spans(state_stats, action_stats, minimum_spans):
    adjustments = []
    for target, block, threshold in zip(
        ("state", "action_rel"), (state_stats, action_stats), minimum_spans, strict=True
    ):
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError(f"Invalid {target} quantile span threshold: {threshold}")
        # Leave a small margin above the strict limit after casting to processor float32.
        span = threshold * 1.001
        for idx, (lo, hi) in enumerate(zip(block["q01"], block["q99"], strict=True)):
            if hi - lo >= span:
                continue
            center = (lo + hi) / 2
            new_lo, new_hi = center - span / 2, center + span / 2
            block["q01"][idx], block["q99"][idx] = new_lo, new_hi
            adjustments.append(
                {"target": target, "idx": idx, "rule": "minimum_quantile_span", "old": [lo, hi],
                 "new": [new_lo, new_hi]}
            )
    return {"adjustments_count": len(adjustments), "adjustments": adjustments}


def build_norm_stats(
    train_dir: Path = TRAIN_DIR,
    out_dir: Path = DEFAULT_OUT,
    chunk_stride: int = 1,
    *,
    protect_narrow_channels: bool = False,
    minimum_quantile_spans: list[float] | None = None,
    left_arm_delta_min_span: float | None = None,
) -> tuple[Path, Path]:
    info = json.loads((train_dir / "meta/info.json").read_text(encoding="utf-8"))
    snames_all = info["features"]["observation.state"]["names"]
    anames_all = info["features"]["action"]["names"]
    state_names = [snames_all[i] for i in STATE_JOINT_INDICES]
    action_names = [anames_all[i] for i in ACTION_JOINT_INDICES]
    if left_arm_delta_min_span is not None and any(
        not action_names[idx].startswith("left_arm.") for idx in LEFT_ARM_LOCAL_INDICES
    ):
        raise ValueError("Left-arm delta bounds require left-arm joints in the first seven action channels")

    all_states: list[np.ndarray] = []
    all_rel_actions: list[np.ndarray] = []
    total_frames = 0
    total_eps = int(info["total_episodes"])

    for ep in range(total_eps):
        tbl = pq.read_table(train_dir / f"data/chunk-000/episode_{ep:06d}.parquet", columns=["observation.state", "action"])
        st = np.stack(tbl["observation.state"].to_numpy()).astype(np.float64)[:, STATE_JOINT_INDICES]
        ac = np.stack(tbl["action"].to_numpy()).astype(np.float64)[:, ACTION_JOINT_INDICES]
        n = len(st)
        total_frames += n
        all_states.append(st)

        # Compute exact chunk-horizon relative actions matching RelativeActionsProcessorStep:
        # for each anchor frame t, rel_chunk[k, :14] = ac[min(t+k, n-1), :14] - st[t, :14]
        anchors = np.arange(0, n, chunk_stride)
        offsets = np.arange(CHUNK_SIZE)
        idx_mat = np.minimum(anchors[:, None] + offsets[None, :], n - 1)  # (M, 30)
        chunks = ac[idx_mat].copy()  # (M, 30, 28)
        chunks[:, :, :14] -= st[anchors, None, :14]
        all_rel_actions.append(chunks.reshape(-1, len(ACTION_JOINT_INDICES)))

    states_np = np.concatenate(all_states, axis=0)
    rel_actions_np = np.concatenate(all_rel_actions, axis=0)

    state_stats = compute_stats_block(states_np)
    action_stats = compute_stats_block(rel_actions_np)
    if minimum_quantile_spans is None:
        prot = apply_physical_protections(
            state_stats, action_stats, protect_narrow_channels=protect_narrow_channels
        )
        limits = (0.15, 0.15)
    else:
        if protect_narrow_channels:
            raise ValueError("Choose either the V2 narrowing protections or explicit quantile span limits")
        prot = widen_quantile_spans(state_stats, action_stats, minimum_quantile_spans)
        limits = minimum_quantile_spans

    if left_arm_delta_min_span is not None:
        prot["adjustments"].extend(extend_left_arm_delta_bounds(action_stats, left_arm_delta_min_span))
        prot["adjustments_count"] = len(prot["adjustments"])

    # Sanity check: all q99 > q01 and all values finite
    for label, blk, limit in zip(("state", "actions"), (state_stats, action_stats), limits, strict=True):
        q01 = np.asarray(blk["q01"], dtype=np.float32)
        q99 = np.asarray(blk["q99"], dtype=np.float32)
        if not (np.isfinite(q01).all() and np.isfinite(q99).all()):
            raise RuntimeError(f"Non-finite quantiles in {label}")
        bad = np.flatnonzero(q99 - q01 <= limit)
        if bad.size:
            raise RuntimeError(f"Quantile span must exceed {limit} in {label} dims: {bad.tolist()}")

    out_dir.mkdir(parents=True, exist_ok=True)
    norm_payload = {
        "norm_stats": {
            "state": state_stats,
            "actions": action_stats,
        }
    }
    norm_path = out_dir / "norm_stats.json"
    norm_bytes = (json.dumps(norm_payload, indent=2) + "\n").encode("utf-8")
    norm_path.write_bytes(norm_bytes)
    sha256 = hashlib.sha256(norm_bytes).hexdigest()

    meta_payload = {
        "generated_at": now_iso(),
        "dataset": str(train_dir),
        "norm_stats_sha256": sha256,
        "fit_episodes": total_eps,
        "fit_frames": total_frames,
        "rel_action_samples": int(len(rel_actions_np)),
        "chunk_size": CHUNK_SIZE,
        "chunk_stride": chunk_stride,
        "protect_narrow_channels": protect_narrow_channels,
        "minimum_quantile_spans": minimum_quantile_spans,
        "left_arm_delta_min_span": left_arm_delta_min_span,
        "action_representation": "delta_joint_plus_abs_hand_chassis",
        "use_relative_actions": True,
        "relative_mask": RELATIVE_MASK,
        "relative_exclude_joints": RELATIVE_EXCLUDE_JOINTS,
        "state_dim": len(STATE_JOINT_INDICES),
        "action_dim": len(ACTION_JOINT_INDICES),
        "pad_dim": 32,
        "state_source_indices": STATE_JOINT_INDICES,
        "action_source_indices": ACTION_JOINT_INDICES,
        "cameras_in_model": ["head_left", "left_wrist", "right_wrist"],
        "excluded_state_dims": ["left/right_arm_pose", "body.waist_*", "torso.height", "torso.qvel", "chassis.*_velocity", "tactile"],
        "excluded_action_dims": ["left/right_arm_pose", "base.*", "torso.velocity"],
        "protections": prot,
        "audit": {
            "state": {
                "names": state_names,
                "q01": [round(x, 5) for x in state_stats["q01"]],
                "q99": [round(x, 5) for x in state_stats["q99"]],
                "span": [round(b - a, 5) for a, b in zip(state_stats["q01"], state_stats["q99"])],
            },
            "actions": {
                "names": action_names,
                "q01": [round(x, 5) for x in action_stats["q01"]],
                "q99": [round(x, 5) for x in action_stats["q99"]],
                "span": [round(b - a, 5) for a, b in zip(action_stats["q01"], action_stats["q99"])],
            },
        },
    }
    constraints_path = train_dir / "meta/control_constraints.json"
    if constraints_path.exists():
        meta_payload["control_constraints"] = json.loads(constraints_path.read_text(encoding="utf-8"))
    meta_path = out_dir / "norm_metadata.json"
    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return norm_path, meta_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--chunk-stride", type=int, default=1)
    ap.add_argument("--protect-narrow-channels", action="store_true")
    ap.add_argument("--minimum-quantile-spans", nargs=2, type=float, metavar=("STATE", "ACTION"))
    ap.add_argument("--left-arm-delta-min-span", type=float, metavar="RAD")
    args = ap.parse_args()
    norm_path, meta_path = build_norm_stats(
        args.train_dir, args.out_dir, chunk_stride=args.chunk_stride,
        protect_narrow_channels=args.protect_narrow_channels,
        minimum_quantile_spans=args.minimum_quantile_spans,
        left_arm_delta_min_span=args.left_arm_delta_min_span,
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print(f"NORM_STATS_OK path={norm_path} sha256={meta['norm_stats_sha256']}")
    print(f"  state_dim={meta['state_dim']} action_dim={meta['action_dim']} rel_samples={meta['rel_action_samples']}")
    print(f"  min state span={min(meta['audit']['state']['span']):.4f}  min action span={min(meta['audit']['actions']['span']):.4f}")


if __name__ == "__main__":
    main()
