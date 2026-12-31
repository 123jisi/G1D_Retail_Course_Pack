#!/usr/bin/env python3
"""Run one real recorded G1-D RGB/state frame through GR00T without DDS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from vla.eval_g1d_groot import ACTION_WIDTHS, DEFAULT_ACTION_KEYS, action_chunk, load_policy, policy_input
from vla.g1d_observation_builder import CAMERA_KEYS, G1DObservationBuilder, split_action


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/home/sl/groot/g1d_data_lerobot/g1d_groot_smoke_5step/checkpoint-5"),
    )
    parser.add_argument("--episode", type=Path, default=Path("/home/sl/groot/g1d_data/cube1/episode_0001"))
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--task", default="", help="override the recorded task goal")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--embodiment-tag", default="NEW_EMBODIMENT")
    parser.add_argument("--denoising-steps", type=int, default=4)
    return parser.parse_args()


def _scalar(value: object, default: float = 0.0) -> float:
    array = np.asarray(value if value not in (None, []) else default, dtype=np.float32).reshape(-1)
    if array.size != 1:
        raise ValueError(f"expected scalar, got {array.shape}")
    return float(array[0])


def _raw_action(frame: dict) -> np.ndarray:
    actions = frame["actions"]
    values = {
        "left_arm.qpos": actions["left_arm"]["qpos"],
        "right_arm.qpos": actions["right_arm"]["qpos"],
        "left_arm_pose.qpos": actions["left_arm_pose"]["qpos"],
        "right_arm_pose.qpos": actions["right_arm_pose"]["qpos"],
        "left_ee.qpos": actions["left_ee"]["qpos"],
        "right_ee.qpos": actions["right_ee"]["qpos"],
        "body.qpos": actions["body"]["qpos"],
        "torso.qvel": [_scalar(actions.get("torso", {}).get("qvel", 0.0))],
        "chassis.qvel": actions.get("chassis", {}).get("qvel", [0.0, 0.0]),
    }
    result = np.concatenate(
        [np.asarray(values[key], dtype=np.float32).reshape(width) for key, width in zip(DEFAULT_ACTION_KEYS, ACTION_WIDTHS, strict=True)]
    )
    return result


def main() -> int:
    args = parse_args()
    raw = json.loads((args.episode / "data.json").read_text(encoding="utf-8"))
    frame = raw["data"][args.frame]
    states = frame["states"]
    arm = np.asarray(states["left_arm"]["qpos"] + states["right_arm"]["qpos"], dtype=np.float32)
    hands = np.asarray(states["left_ee"]["qpos"] + states["right_ee"]["qpos"], dtype=np.float32)
    body = np.asarray(states["body"]["qpos"], dtype=np.float32)
    torso = states.get("torso", {})
    chassis = states.get("chassis", {}).get("qvel", [0.0, 0.0])

    builder = G1DObservationBuilder()
    state = builder.build_state(
        arm_q=arm,
        hand_q=hands,
        body_q=body,
        torso_height=_scalar(torso.get("height", 0.0)),
        torso_qvel=_scalar(torso.get("qvel", 0.0)),
        chassis_qvel=chassis,
    )
    recorded_poses = np.asarray(
        states["left_arm_pose"]["qpos"] + states["right_arm_pose"]["qpos"], dtype=np.float32
    )
    pose_error = float(np.max(np.abs(state[14:26] - recorded_poses)))

    images: dict[str, np.ndarray] = {}
    for key, color_key in zip(CAMERA_KEYS, ("color_0", "color_1", "color_2", "color_3"), strict=True):
        bgr = cv2.imread(str(args.episode / frame["colors"][color_key]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(args.episode / frame["colors"][color_key])
        images[key] = builder.image_to_rgb(bgr)

    task = args.task or str(raw.get("text", {}).get("goal", ""))
    policy_args = SimpleNamespace(
        checkpoint=args.checkpoint,
        embodiment_tag=args.embodiment_tag,
        device=args.device,
        denoising_steps=args.denoising_steps,
    )
    policy = load_policy(policy_args)
    outputs, _ = policy.get_action(policy_input(policy, state, images, task))
    chunk = action_chunk(outputs)
    # Exercise the final router for every predicted frame, still without DDS.
    routes = [split_action(row) for row in chunk]
    gt = _raw_action(frame)
    report = {
        "checkpoint": str(args.checkpoint),
        "episode": str(args.episode),
        "frame": args.frame,
        "task": task,
        "state_shape": list(state.shape),
        "pose_max_abs_error": pose_error,
        "rgb": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in images.items()},
        "policy_output_shapes": {key: list(np.asarray(outputs[key]).shape) for key in DEFAULT_ACTION_KEYS},
        "action_chunk_shape": list(chunk.shape),
        "action_chunk_finite": bool(np.all(np.isfinite(chunk))),
        "arm_action_min": float(np.min(chunk[:, :14])),
        "arm_action_max": float(np.max(chunk[:, :14])),
        "arm_action_first": chunk[0, :14].tolist(),
        "arm_action_max_step_delta": float(np.max(np.abs(np.diff(chunk[:, :14], axis=0)))),
        "first_action_vs_gt_mae": float(np.mean(np.abs(chunk[0] - gt))),
        "routed_frames": len(routes),
        "routed_widths": {name: int(value.size) for name, value in routes[0].items()},
        "publishes": False,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if state.shape != (77,) or chunk.shape[1] != 44 or pose_error > 1e-5 or not report["action_chunk_finite"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
