#!/usr/bin/env python3
"""Run NVIDIA GR00T inference on the G1-D 77D/44D contract.

The default is shadow inference: it receives real camera/state data only when
``--live`` is selected but never constructs a DDS publisher.  ``--enable-
hardware`` is intentionally a separate, confirmed action and is restricted to
G1-D arm motors 15..28 plus BrainCo Hand2 axes in official order.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ISAAC_ROOT = Path("/home/sl/groot/Isaac-GR00T")
UNITREE_ROOT = Path("/home/sl/groot/unitree_lerobot")
for entry in (ROOT, ISAAC_ROOT, UNITREE_ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from vla.g1d_brainco_robot import G1DBrainCoRobot  # noqa: E402
from vla.g1d_bridge_client import G1DBridgeClient  # noqa: E402
from vla.g1d_action_executor import (  # noqa: E402
    FIRST_ACTION_HOLD_SECONDS,
    G1DAdaptiveGatedSmoother,
    G1DActionExecutor,
    G1DMotionLimitConfig,
    G1DMotionLimiter,
    blend_action_chunk_boundary,
    exponential_smooth_action_chunk,
)
from vla.g1d_action_trace import G1DActionTraceRecorder  # noqa: E402
from vla.g1d_observation_builder import ACTION_DIM, CAMERA_KEYS, G1DObservationBuilder  # noqa: E402
from vla.g1d_tactile_features import COMPACT_TACTILE_DIM, compact_tactile, policy_state_with_tactile  # noqa: E402
from vla.g1d_tactile_observer import G1DTactileObserver, empty_tactile_snapshot  # noqa: E402
from vla.g1d_tactile_trace import G1DTactileTraceRecorder  # noqa: E402
from vla.g1d_rtc import (  # noqa: E402
    G1DRTCPolicyAdapter,
    RTCChunkScheduler,
    RTCDeadlineMiss,
    recommended_frozen_steps,
    validate_rtc_config,
)

DEFAULT_CHECKPOINT = Path("/home/sl/groot/Isaac-GR00T/checkpoints/GR00T-N1.7-3B")
DEFAULT_ACTION_TRACE_DATASET = Path("/home/sl/groot/g1d_data_lerobot/datasets/active/local_motion_storage_20260913_lerobot")
DEFAULT_ACTION_TRACE_ROOT = ROOT / "outputs" / "action_traces"
DEFAULT_ACTION_KEYS = ("left_arm.qpos", "right_arm.qpos", "left_arm_pose.qpos", "right_arm_pose.qpos", "left_ee.qpos", "right_ee.qpos", "body.qpos", "torso.qvel", "chassis.qvel")
DEFAULT_STATE_KEYS = ("left_arm.qpos", "right_arm.qpos", "left_arm_pose.qpos", "right_arm_pose.qpos", "left_ee.qpos", "right_ee.qpos", "body.qpos", "torso.height", "torso.qvel", "chassis.qvel")
ACTION_WIDTHS = (7, 7, 6, 6, 6, 6, 3, 1, 2)
STATE_WIDTHS = (7, 7, 6, 6, 6, 6, 35, 1, 1, 2)
TACTILE_STATE_WIDTHS = {**dict(zip(DEFAULT_STATE_KEYS, STATE_WIDTHS, strict=True)), "tactile.compact": COMPACT_TACTILE_DIM}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--task", required=False, default="")
    parser.add_argument("--embodiment-tag", default="NEW_EMBODIMENT")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--network-interface", default="eno1")
    parser.add_argument(
        "--arm-transport",
        choices=("official-cpp", "python-lowcmd"),
        default="official-cpp",
        help="send model arm q through native G1-D ARM Example C++ (default)",
    )
    parser.add_argument("--image-host", default="192.168.123.164")
    parser.add_argument("--dds-bridge-endpoint", default="tcp://127.0.0.1:5567")
    parser.add_argument("--dds-bridge-python", type=Path, default=Path("/home/sl/miniconda3/envs/g1d-xr-teleop/bin/python"))
    parser.add_argument("--dds-bridge-startup-timeout", type=float, default=120.0)
    parser.add_argument("--frequency", type=float, default=30.0, help="GR00T action-label trajectory frequency in Hz")
    parser.add_argument("--controller-frequency", type=float, default=200.0, help="target frequency for the trajectory adapter in Hz")
    parser.add_argument("--live", action="store_true", help="read official ImageClient and G1-D DDS state")
    parser.add_argument("--synthetic-smoke", action="store_true", help="run five offline zero-observation policy calls")
    parser.add_argument("--enable-hardware", action="store_true", help="allow official LowCmd arms + bilateral Hand2 output")
    parser.add_argument(
        "--arms-only-with-static-hand-state",
        action="store_true",
        help="hardware override: official LowCmd arms only; use static non-arm input if Hand2/height/odom state topics are absent and never publish Hand2 commands",
    )
    parser.add_argument(
        "--allow-static-chassis-fallback",
        action="store_true",
        help="explicitly use chassis.qvel=[0,0] if odom is missing; height and Hand2 must still be live",
    )
    parser.add_argument(
        "--allow-static-aux-state",
        action="store_true",
        help="keep Hand2 state/output live while statically filling missing height and odom observation",
    )
    parser.add_argument(
        "--allow-static-hand-state-for-output",
        action="store_true",
        help="publish model Hand2 actions while temporarily using static Hand2 observation",
    )
    parser.add_argument("--confirm", default="", help=argparse.SUPPRESS)
    parser.add_argument("--max-chunks", type=int, default=0, help="0 runs until Ctrl+C")
    parser.add_argument("--execution-horizon", type=int, default=16, help="number of predicted chunk frames to execute")
    parser.add_argument("--temporal-ensemble", action="store_true", help="async ACT-style joint TE with WLA temporal weights")
    parser.add_argument("--te-replan-frames", type=int, default=4)
    parser.add_argument("--te-model-timeout", type=float, default=2.0)
    parser.add_argument("--rtc", action="store_true", help="enable asynchronous Real-Time Chunking")
    parser.add_argument("--rtc-overlap-steps", type=int, default=5)
    parser.add_argument("--rtc-frozen-steps", type=int, default=0, help="0 selects ceil(P90 latency * source_hz) + one frame")
    parser.add_argument("--rtc-ramp-rate", type=float, default=6.0)
    parser.add_argument("--rtc-warmup-calls", type=int, default=3)
    parser.add_argument("--record-action-trajectories", action="store_true", help="save model targets, live feedback, and PNG/SVG trajectory figures")
    parser.add_argument("--tactile", action="store_true", help="use dedicated 127D tactile state and read-only BrainCo DDS")
    parser.add_argument(
        "--three-cam",
        action="store_true",
        help="use the non-tactile bread/toy 3-camera modality (head_left, left_wrist, right_wrist)",
    )
    parser.add_argument(
        "--tactile-3cam", action="store_true",
        help="use the tactile 3-camera modality (head_left, left_wrist, right_wrist); required for bread/toy tactile checkpoints trained without head_right",
    )
    parser.add_argument("--tactile-stale-after-ms", type=float, default=500.0)
    parser.add_argument("--tactile-trace-output-root", type=Path, default=ROOT / "outputs" / "tactile_traces")
    parser.add_argument("--tactile-trace-run-name", default="")
    parser.add_argument("--no-record-tactile-trace", action="store_false", dest="record_tactile_trace", default=True)
    parser.add_argument("--action-trace-dataset", type=Path, default=DEFAULT_ACTION_TRACE_DATASET)
    parser.add_argument("--action-trace-output-root", type=Path, default=DEFAULT_ACTION_TRACE_ROOT)
    parser.add_argument("--action-trace-run-name", default="")
    parser.add_argument("--debug-action-executor", action="store_true", help="print chunk and resampled-trajectory timing diagnostics")
    parser.add_argument(
        "--motion-limit-strategy",
        choices=("none", "feedforward-dual"),
        default="none",
        help="shadow-only arm EMA/feed-forward speed/acceleration caps; hand commands bypass smoothing and ramps",
    )
    parser.add_argument("--slow-arm-velocity", type=float, default=0.25, help="slow arm cap in rad/s")
    parser.add_argument("--slow-arm-acceleration", type=float, default=0.75, help="slow arm cap in rad/s^2")
    parser.add_argument("--fast-arm-velocity", type=float, default=0.40, help="sustained-motion arm cap in rad/s")
    parser.add_argument("--fast-arm-acceleration", type=float, default=1.50, help="sustained-motion arm cap in rad/s^2")
    parser.add_argument("--fast-motion-threshold", type=float, default=0.12, help="sustained source-rate motion threshold in rad/s")
    parser.add_argument(
        "--linear-interpolation",
        action="store_true",
        help="linearly interpolate arms at controller rate and blend arm chunk boundaries; hands remain source-frame holds",
    )
    parser.add_argument(
        "--ema-smoothing-alpha",
        type=float,
        default=None,
        help="arm-only EMA at 30 Hz; hand commands bypass smoothing; mutually exclusive with --linear-interpolation",
    )
    parser.add_argument(
        "--adaptive-gated-smoothing",
        action="store_true",
        help="use the archived B/adaptive-gated arm filter and 0.4 rad/s, 1.5 rad/s^2 200-Hz limiter; hands remain source-frame holds",
    )
    parser.add_argument(
        "--interpolation-seconds",
        type=float,
        default=0.2,
        help="initial live-state and synchronous chunk-boundary transition duration (default: 0.2 s)",
    )
    parser.add_argument("--freeze-first-action", action="store_true", help="execute only action_chunk[0], holding it for two seconds at controller frequency")
    parser.add_argument("--state-timeout", type=float, default=5.0, help="seconds to wait for every required DDS state topic")
    parser.add_argument("--image-timeout", type=float, default=8.0, help="seconds to wait for all four valid BGR frames")
    parser.add_argument("--denoising-steps", type=int, default=4)
    parser.add_argument("--verify-lerobot-loader", action="store_true", help="test the checkpoint against Unitree LeRobot config loading only")
    return parser.parse_args()


def verify_lerobot_loader(checkpoint: Path) -> int:
    """Perform the required no-robot compatibility gate without conversion."""
    config_path = checkpoint / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"checkpoint config does not exist: {config_path}")
    checkpoint_model_type = json.loads(config_path.read_text(encoding="utf-8")).get("model_type")
    # Unitree's pinned LeRobot v0.4.1 exposes a Groot policy, whereas the
    # NVIDIA checkpoint is a Transformers ``Gr00tN1d7`` model.  These are not
    # a shared serialized-policy format.  Decide before importing optional
    # LeRobot dependencies so this gate is reproducible on the inference host.
    if checkpoint_model_type == "Gr00tN1d7":
        print(json.dumps({"compatible": False, "loader": "LeRobot make_policy", "checkpoint": str(checkpoint), "checkpoint_model_type": checkpoint_model_type, "reason": "NVIDIA Gr00tN1d7 Transformers checkpoint is not a Unitree LeRobot serialized policy; use the native NVIDIA Gr00tPolicy adapter."}))
        return 3
    sys.path.insert(0, str(UNITREE_ROOT / "unitree_lerobot" / "lerobot" / "src"))
    try:
        from lerobot.configs.policies import PreTrainedConfig
        config = PreTrainedConfig.from_pretrained(checkpoint)
        print(json.dumps({"compatible": True, "loader": "LeRobot PreTrainedConfig", "policy_type": config.type}))
        return 0
    except Exception as error:
        # A failure is expected for the NVIDIA Gr00tN1d7 format.  It is a gate,
        # not a request to translate weights or rewrite a network.
        print(json.dumps({"compatible": False, "loader": "LeRobot PreTrainedConfig", "checkpoint": str(checkpoint), "checkpoint_model_type": checkpoint_model_type, "error": str(error)}))
        return 3


def action_chunk(action: dict[str, Any]) -> np.ndarray:
    """Reassemble NVIDIA modality outputs into the canonical ``[H, 44]`` chunk."""
    chunks: list[np.ndarray] = []
    horizon: int | None = None
    for key, width in zip(DEFAULT_ACTION_KEYS, ACTION_WIDTHS, strict=True):
        if key not in action:
            raise KeyError(f"NVIDIA policy action lacks '{key}'; available={sorted(action)}")
        value = np.asarray(action[key], dtype=np.float32)
        if value.ndim == 3:
            if value.shape[0] != 1:
                raise ValueError(f"{key} policy batch must be one, got {value.shape}")
            value = value[0]
        elif value.ndim == 1:
            value = value[None, :]
        elif value.ndim != 2:
            raise ValueError(f"{key} action must have [B,H,D], [H,D] or [D], got {value.shape}")
        if value.shape[1] != width:
            raise ValueError(f"{key} action width must be {width}, got {value.shape}")
        if horizon is None:
            horizon = value.shape[0]
        elif value.shape[0] != horizon:
            raise ValueError(f"inconsistent action horizons: expected {horizon}, {key} has {value.shape[0]}")
        chunks.append(value)
    result = np.concatenate(chunks, axis=1)
    if result.ndim != 2 or result.shape[1] != ACTION_DIM or not np.all(np.isfinite(result)):
        raise ValueError(f"NVIDIA action keys do not form a finite [H,44] contract: {result.shape}")
    return result


def rtc_action_chunk(action: dict[str, Any], *, horizon: int) -> np.ndarray:
    """Select RTC's source-rate window from a policy chunk.

    GR00T-N1.7 checkpoints may retain their trained 16-frame output even when
    RTC requests a shorter execution horizon.  RTC conditions the next
    prediction on, schedules, and records only the configured prefix.
    """
    predicted = action_chunk(action)
    if predicted.shape[0] < horizon:
        raise ValueError(
            f"RTC requires at least [{horizon},{ACTION_DIM}], got {predicted.shape}"
        )
    return predicted[:horizon].copy()


def load_policy(args: argparse.Namespace) -> Any:
    if args.tactile_3cam and not args.tactile:
        raise ValueError("--tactile-3cam requires --tactile")
    if args.tactile and args.three_cam:
        raise ValueError("--three-cam is for non-tactile checkpoints; use --tactile-3cam instead")
    if args.tactile:
        if args.tactile_3cam:
            from vla import g1d_gr00t_tactile_3cam_modality as _g1d_gr00t_modality  # noqa: F401
        else:
            from vla import g1d_gr00t_tactile_modality as _g1d_gr00t_modality  # noqa: F401
    elif args.three_cam:
        from vla import g1d_gr00t_bread_toy_3cam_modality as _g1d_gr00t_modality  # noqa: F401
    else:
        from vla import g1d_gr00t_modality as _g1d_gr00t_modality  # noqa: F401
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.resolve(args.embodiment_tag), model_path=str(args.checkpoint), device=args.device)
    policy.model.action_head.num_inference_timesteps = args.denoising_steps
    return policy


def policy_input(policy: Any, state: np.ndarray, images: dict[str, np.ndarray], task: str) -> dict[str, Any]:
    """Build NVIDIA's native modality dictionary; no LeRobot policy shim."""
    state = np.asarray(state, dtype=np.float32)
    state_keys = tuple(policy.get_modality_config()["state"].modality_keys)
    widths = tuple(TACTILE_STATE_WIDTHS[key] for key in state_keys)
    if state.shape != (sum(widths),) or not np.all(np.isfinite(state)):
        raise ValueError(f"policy state must be finite {sum(widths)}D, got {state.shape}")
    video_keys = tuple(policy.get_modality_config()["video"].modality_keys)
    if not set(video_keys).issubset(images):
        raise ValueError(f"policy requires video keys {video_keys}, got {tuple(images)}")
    result: dict[str, Any] = {}
    cursor = 0
    for key, width in zip(state_keys, widths, strict=True):
        # parse_observation_gr00t adds batch; provide only the time dimension.
        result[f"state.{key}"] = state[cursor:cursor + width][None, :]
        cursor += width
    for key in video_keys:
        image = np.asarray(images[key])
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"{key} image must be RGB uint8 HxWx3, got {image.shape}/{image.dtype}")
        result[f"video.{key}"] = image[None, :, :, :]
    for key in policy.get_modality_config()["language"].modality_keys:
        result[key] = task
    from gr00t.data.utils import parse_observation_gr00t
    return parse_observation_gr00t(result, policy.get_modality_config())


def synthetic_images() -> dict[str, np.ndarray]:
    return {key: np.zeros((224, 224, 3), dtype=np.uint8) for key in CAMERA_KEYS}


def execute_action_chunk(
    robot: Any,
    chunk: np.ndarray,
    *,
    source_frequency: float,
    controller_frequency: float,
    horizon: int,
    freeze_first_action: bool = False,
    linear_interpolation: bool = False,
) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    """Resample published targets before routing through the existing controller."""
    if hasattr(robot, "freeze_first_action") and freeze_first_action:
        return robot.freeze_first_action(
            chunk, source_hz=source_frequency, target_hz=controller_frequency, seconds=FIRST_ACTION_HOLD_SECONDS
        )
    if hasattr(robot, "execute_action_trajectory"):
        return robot.execute_action_trajectory(
            chunk,
            source_hz=source_frequency,
            target_hz=controller_frequency,
            horizon=horizon,
            linear_interpolation=linear_interpolation,
        )
    executor = G1DActionExecutor(
        source_hz=source_frequency,
        target_hz=controller_frequency,
        interpolate_hands=False,
    )
    trajectory = executor.freeze_first(chunk, seconds=FIRST_ACTION_HOLD_SECONDS) if freeze_first_action else executor.trajectory(chunk, horizon=horizon)
    return executor.execute(robot, trajectory), trajectory.diagnostics()


def _rtc_observation(
    *, args: argparse.Namespace, policy: Any, builder: G1DObservationBuilder,
    robot: Any, image_client: Any, camera_config: Any, snapshot: Any | None,
    tactile_observer: G1DTactileObserver | None,
) -> tuple[dict[str, Any], Any | None]:
    if args.synthetic_smoke:
        state = builder.build_state(
            arm_q=np.zeros(14), hand_q=np.zeros(12), body_q=np.zeros(35)
        )
        if args.tactile:
            tactile = empty_tactile_snapshot()
            compact = compact_tactile(
                tactile.left_raw,
                tactile.right_raw,
                tactile.valid,
                tactile.age_ms,
                tactile.left_status,
                tactile.right_status,
            )
            state = policy_state_with_tactile(state, compact)
        return policy_input(policy, state, synthetic_images(), args.task), None
    if snapshot is None:
        snapshot = robot.read_state(timeout=args.state_timeout)
    state = builder.build_state(
        arm_q=snapshot.arm_q,
        hand_q=snapshot.hand_q,
        body_q=snapshot.body_q,
        torso_height=snapshot.torso_height,
        torso_qvel=snapshot.torso_qvel,
        chassis_qvel=snapshot.chassis_qvel,
    )
    if args.tactile:
        if tactile_observer is None:
            raise RuntimeError("tactile RTC requires a live tactile observer")
        tactile = tactile_observer.snapshot()
        compact = compact_tactile(
            tactile.left_raw,
            tactile.right_raw,
            tactile.valid,
            tactile.age_ms,
            tactile.left_status,
            tactile.right_status,
        )
        state = policy_state_with_tactile(state, compact)
    images = builder.build_images_from_client(
        image_client,
        camera_config,
        timeout=args.image_timeout,
        required_camera_keys=tuple(policy.get_modality_config()["video"].modality_keys),
    )
    return policy_input(policy, state, images, args.task), snapshot


def configure_rtc(
    args: argparse.Namespace, policy: Any, builder: G1DObservationBuilder
) -> tuple[G1DRTCPolicyAdapter, dict[str, Any]]:
    """Profile policy latency before constructing any hardware publisher."""
    warmup_state = builder.build_state(
        arm_q=np.zeros(14), hand_q=np.zeros(12), body_q=np.zeros(35)
    )
    if args.tactile:
        tactile = empty_tactile_snapshot()
        compact = compact_tactile(
            tactile.left_raw,
            tactile.right_raw,
            tactile.valid,
            tactile.age_ms,
            tactile.left_status,
            tactile.right_status,
        )
        warmup_state = policy_state_with_tactile(warmup_state, compact)
    warmup_input = policy_input(
        policy,
        warmup_state,
        synthetic_images(),
        args.task,
    )
    warmup_latencies: list[float] = []
    for _ in range(args.rtc_warmup_calls):
        started = time.perf_counter()
        predicted = rtc_action_chunk(
            policy.get_action(warmup_input)[0], horizon=args.execution_horizon
        )
        warmup_latencies.append(time.perf_counter() - started)
    latencies: list[float] = []
    for _ in range(args.rtc_warmup_calls):
        started = time.perf_counter()
        predicted = rtc_action_chunk(
            policy.get_action(warmup_input)[0], horizon=args.execution_horizon
        )
        latencies.append(time.perf_counter() - started)
    recommended, p90 = recommended_frozen_steps(latencies, args.frequency)
    frozen = args.rtc_frozen_steps or recommended
    try:
        validate_rtc_config(
            horizon=args.execution_horizon,
            overlap_steps=args.rtc_overlap_steps,
            frozen_steps=frozen,
        )
    except ValueError as error:
        raise RuntimeError(
            "RTC latency/config gate failed before robot startup: "
            f"p90={p90:.6f}s recommended_frozen_steps={recommended} "
            f"selected={frozen} horizon={args.execution_horizon} overlap={args.rtc_overlap_steps}"
        ) from error
    if args.enable_hardware and args.rtc_frozen_steps and frozen < recommended:
        raise RuntimeError(
            f"explicit RTC frozen_steps={frozen} is below profiled safe value {recommended}"
        )
    adapter = G1DRTCPolicyAdapter(
        policy,
        action_keys=DEFAULT_ACTION_KEYS,
        action_widths=ACTION_WIDTHS,
        horizon=args.execution_horizon,
        overlap_steps=args.rtc_overlap_steps,
        frozen_steps=frozen,
        ramp_rate=args.rtc_ramp_rate,
    )
    return adapter, {
        "warmup_latencies_seconds": warmup_latencies,
        "latencies_seconds": latencies,
        "p90_seconds": p90,
        "recommended_frozen_steps": recommended,
        "frozen_steps": frozen,
        "overlap_steps": args.rtc_overlap_steps,
        "trigger_step": args.execution_horizon - args.rtc_overlap_steps,
        "ramp_rate": args.rtc_ramp_rate,
    }


def run_rtc_loop(
    *, args: argparse.Namespace, policy: Any, rtc_policy: G1DRTCPolicyAdapter,
    builder: G1DObservationBuilder, robot: Any, image_client: Any, camera_config: Any,
    action_trace: G1DActionTraceRecorder | None = None,
    tactile_observer: G1DTactileObserver | None = None,
    tactile_trace: G1DTactileTraceRecorder | None = None,
) -> int:
    observation, latest_snapshot = _rtc_observation(
        args=args, policy=policy, builder=builder, robot=robot,
        image_client=image_client, camera_config=camera_config, snapshot=None,
        tactile_observer=tactile_observer,
    )
    first_action, first_info = rtc_policy.get_action(observation)
    first_chunk = rtc_action_chunk(first_action, horizon=args.execution_horizon)
    initial_interpolation = None
    if args.linear_interpolation:
        transition_frames = min(
            args.execution_horizon,
            max(1, int(np.ceil(args.interpolation_seconds * args.frequency))),
        )
        anchor_action = first_chunk[0].copy()
        if latest_snapshot is None:
            anchor_action[:14] = 0.0
            anchor_action[26:38] = 0.0
            anchor_source = "synthetic_zero_state"
        else:
            anchor_action[:14] = latest_snapshot.arm_q
            anchor_action[26:38] = latest_snapshot.hand_q
            anchor_source = "live_state"
        raw_first_jump = float(
            np.max(
                np.abs(
                    first_chunk[0, np.r_[0:14, 26:38]]
                    - anchor_action[np.r_[0:14, 26:38]]
                )
            )
        )
        first_chunk = blend_action_chunk_boundary(
            first_chunk,
            anchor_action,
            transition_frames=transition_frames,
        )
        initial_interpolation = {
            "type": "linear",
            "anchor": anchor_source,
            "transition_frames": transition_frames,
            "transition_seconds": args.interpolation_seconds,
            "raw_first_jump_max": raw_first_jump,
            "blended_first_jump_max": float(
                np.max(
                    np.abs(
                        first_chunk[0, np.r_[0:14, 26:38]]
                        - anchor_action[np.r_[0:14, 26:38]]
                    )
                )
            ),
        }
    scheduler = RTCChunkScheduler(
        horizon=args.execution_horizon,
        overlap_steps=args.rtc_overlap_steps,
        frozen_steps=rtc_policy.frozen_steps,
    )
    scheduler.start(first_chunk)
    if action_trace is not None:
        action_trace.record_chunk(chunk=0, rtc_generation=0, action_chunk=first_chunk)
    if tactile_trace is not None:
        tactile_trace.record_chunk(
            chunk=0, action_chunk=first_chunk, timestamp_ns=time.time_ns()
        )
    print(json.dumps({"rtc": "started", "initial_inference_seconds": first_info.get("inference_seconds"), "linear_interpolation": bool(args.linear_interpolation), "initial_interpolation": initial_interpolation, "scheduler": scheduler.diagnostics()}, ensure_ascii=False), flush=True)

    future: Future[tuple[dict[str, Any], float]] | None = None
    future_base_generation: int | None = None
    predicted_chunks = 1
    interval_index = 0
    last_route: dict[str, np.ndarray] | None = None
    executor = G1DActionExecutor(
        source_hz=args.frequency,
        target_hz=args.controller_frequency,
        interpolate_hands=False,
    )
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="g1d-rtc")

    def infer(snapshot: Any, previous: np.ndarray) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        candidate_input, _ = _rtc_observation(
            args=args, policy=policy, builder=builder, robot=robot,
            image_client=image_client, camera_config=camera_config, snapshot=snapshot,
            tactile_observer=tactile_observer,
        )
        output, _ = rtc_policy.get_action(candidate_input, previous)
        return output, time.perf_counter() - started

    try:
        while True:
            if future is not None and future.done():
                candidate_action, elapsed = future.result()
                candidate_chunk = rtc_action_chunk(
                    candidate_action, horizon=args.execution_horizon
                )
                scheduler.accept_candidate(
                    base_generation=int(future_base_generation),
                    chunk=candidate_chunk,
                    inference_seconds=elapsed,
                )
                if action_trace is not None:
                    action_trace.record_chunk(
                        chunk=predicted_chunks,
                        rtc_generation=scheduler.generation + 1,
                        action_chunk=candidate_chunk,
                    )
                if tactile_trace is not None:
                    tactile_trace.record_chunk(
                        chunk=predicted_chunks,
                        action_chunk=candidate_chunk,
                        timestamp_ns=time.time_ns(),
                    )
                future = None
                future_base_generation = None
                predicted_chunks += 1

            switched = scheduler.maybe_switch()
            if switched is not None:
                print(json.dumps({"rtc": "switch", "predicted_chunks": predicted_chunks, "source_intervals": interval_index, "publish": args.enable_hardware, "scheduler": scheduler.diagnostics()}, ensure_ascii=False), flush=True)

            can_predict = args.max_chunks == 0 or predicted_chunks < args.max_chunks
            if scheduler.should_trigger() and can_predict:
                if future is not None:
                    raise RuntimeError("RTC attempted to overlap two policy calls")
                future_base_generation, previous = scheduler.mark_triggered()
                future = pool.submit(infer, latest_snapshot, previous)

            if scheduler.cursor >= scheduler.horizon:
                if not can_predict and future is None:
                    break
                raise RTCDeadlineMiss("RTC candidate was not ready before the active action chunk expired")

            start_action, end_action = scheduler.interval()
            if tactile_trace is not None:
                if latest_snapshot is None or tactile_observer is None:
                    raise RuntimeError("RTC tactile tracing requires live robot and tactile feedback")
                tactile = tactile_observer.snapshot()
                compact = compact_tactile(
                    tactile.left_raw,
                    tactile.right_raw,
                    tactile.valid,
                    tactile.age_ms,
                    tactile.left_status,
                    tactile.right_status,
                )
                tactile_trace.record(
                    chunk=scheduler.generation,
                    frame=scheduler.cursor,
                    timestamp_ns=time.time_ns(),
                    model_action=start_action,
                    feedback_arm=latest_snapshot.arm_q,
                    feedback_hand=latest_snapshot.hand_q,
                    tactile=tactile,
                    compact=compact,
                )
            if action_trace is not None:
                if latest_snapshot is None:
                    raise RuntimeError("action tracing requires live robot feedback")
                action_trace.record(
                    step=interval_index,
                    rtc_generation=scheduler.generation,
                    model_action=start_action,
                    feedback_arm=latest_snapshot.arm_q,
                    feedback_hand=latest_snapshot.hand_q,
                )
            if hasattr(robot, "execute_action_interval"):
                last_route, latest_snapshot, _ = robot.execute_action_interval(
                    start_action,
                    end_action,
                    source_hz=args.frequency,
                    target_hz=args.controller_frequency,
                    state_timeout=args.state_timeout,
                    interval_index=interval_index,
                    linear_interpolation=args.linear_interpolation,
                )
            else:
                trajectory = executor.interval(
                    start_action, end_action, interval_index=interval_index
                )
                last_route = executor.execute(robot, trajectory)[-1]
            scheduler.advance()
            interval_index += 1
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    print(json.dumps({"rtc": "complete", "predicted_chunks": predicted_chunks, "source_intervals": interval_index, "publish": args.enable_hardware, "scheduler": scheduler.diagnostics(), "last_route": None if last_route is None else {"arms_minmax": [float(last_route["arms"].min()), float(last_route["arms"].max())], "left_hand": last_route["left_hand"].tolist(), "right_hand": last_route["right_hand"].tolist()}, "output_diagnostics": robot.output_diagnostics()}, ensure_ascii=False), flush=True)
    return predicted_chunks


def main() -> int:
    args = parse_args()
    if args.temporal_ensemble:
        if (not args.live or not args.enable_hardware or args.rtc or args.tactile
                or args.adaptive_gated_smoothing or args.ema_smoothing_alpha is not None
                or args.linear_interpolation or args.freeze_first_action
                or args.record_action_trajectories or args.motion_limit_strategy != "none"
                or args.max_chunks != 0):
            raise ValueError('joint TE requires continuous live hardware, without other smoothing/RTC/legacy trace')
        if args.te_replan_frames < 1 or args.te_replan_frames >= 16:
            raise ValueError('TE replanning must overlap the H16 joint prediction')
        if not np.isfinite(args.te_model_timeout) or args.te_model_timeout <= 0:
            raise ValueError('invalid TE model watchdog')
    if args.verify_lerobot_loader:
        return verify_lerobot_loader(args.checkpoint)
    if any(value <= 0 for value in (args.frequency, args.controller_frequency, args.denoising_steps, args.execution_horizon, args.state_timeout, args.image_timeout, args.dds_bridge_startup_timeout)):
        raise ValueError("frequencies, denoising-steps, execution-horizon and timeout values must be positive")
    if args.rtc_warmup_calls <= 0 or args.rtc_frozen_steps < 0 or args.rtc_ramp_rate <= 0:
        raise ValueError("RTC warmup/ramp must be positive and frozen steps must be non-negative")
    if args.rtc and args.freeze_first_action:
        raise ValueError("--rtc and --freeze-first-action are mutually exclusive")
    if args.ema_smoothing_alpha is not None:
        if not np.isfinite(args.ema_smoothing_alpha) or not 0.0 < args.ema_smoothing_alpha <= 1.0:
            raise ValueError("--ema-smoothing-alpha must be in (0, 1]")
        if args.linear_interpolation:
            raise ValueError("--ema-smoothing-alpha and --linear-interpolation are mutually exclusive")
        if args.rtc:
            raise ValueError("--ema-smoothing-alpha is currently supported only without --rtc")
    if args.adaptive_gated_smoothing:
        if args.linear_interpolation or args.ema_smoothing_alpha is not None:
            raise ValueError("--adaptive-gated-smoothing is mutually exclusive with --linear-interpolation and --ema-smoothing-alpha")
        if args.motion_limit_strategy != "none":
            raise ValueError("--adaptive-gated-smoothing includes its own 200 Hz limiter; do not also set --motion-limit-strategy")
        if args.rtc:
            raise ValueError("--adaptive-gated-smoothing is currently supported only without --rtc")
        if args.freeze_first_action:
            raise ValueError("--adaptive-gated-smoothing cannot be combined with --freeze-first-action")
        if args.record_action_trajectories:
            raise ValueError("--adaptive-gated-smoothing does not yet support interval action tracing; use the saved JSON diagnostics and robot feedback instead")
    if not np.isfinite(args.interpolation_seconds) or args.interpolation_seconds <= 0.0:
        raise ValueError("--interpolation-seconds must be positive and finite")
    if args.tactile_stale_after_ms <= 0:
        raise ValueError("--tactile-stale-after-ms must be positive")
    if args.record_action_trajectories and args.freeze_first_action:
        raise ValueError("--record-action-trajectories and --freeze-first-action are mutually exclusive")
    if args.record_action_trajectories and not args.live:
        raise ValueError("action trajectory recording requires --live robot feedback")
    if args.synthetic_smoke == args.live:
        raise ValueError("select exactly one of --synthetic-smoke or --live")
    if args.enable_hardware and not args.live:
        raise ValueError("hardware output requires --live real observations")
    if args.enable_hardware and args.motion_limit_strategy != "none":
        raise ValueError(
            "--motion-limit-strategy is currently shadow-only; hardware output is blocked until "
            "the DDS bridge receives the exact 200 Hz limited trajectory"
        )
    if args.arms_only_with_static_hand_state and not args.enable_hardware:
        raise ValueError("arms-only Hand2 fallback requires --enable-hardware")
    if args.allow_static_aux_state and not args.enable_hardware:
        raise ValueError("static auxiliary hardware mode requires --enable-hardware")
    if args.allow_static_aux_state and args.arms_only_with_static_hand_state:
        raise ValueError("--allow-static-aux-state enables Hand2 and cannot be combined with arms-only mode")
    if args.allow_static_hand_state_for_output and (
        not args.enable_hardware or args.arms_only_with_static_hand_state
    ):
        raise ValueError("static Hand2 observation output mode requires full hardware mode")
    if args.allow_static_chassis_fallback and not args.live:
        raise ValueError("static chassis fallback requires --live")
    if args.enable_hardware:
        expected = "ENABLE G1D GROOT ARMS ONLY" if args.arms_only_with_static_hand_state else "ENABLE G1D GROOT ARMS HAND2"
        confirmation = args.confirm or input(f"Type exactly '{expected}' to enable hardware output: ").strip()
        if confirmation != expected:
            raise PermissionError("hardware confirmation did not match")
    policy = load_policy(args)
    builder = G1DObservationBuilder()
    print(json.dumps({
        "hand_target_policy": "source_frame_hold",
        "hand_ema": False,
        "hand_boundary_ramp": False,
        "hand_linear_interpolation": False,
        "hand_extra_velocity_acceleration_limits": False,
        "hand_safety": "finite checks, 0..1 range guard, existing official speed/timeout/A-handoff",
    }), flush=True)
    rtc_policy = None
    rtc_profile: dict[str, Any] | None = None
    action_trace = None
    tactile_observer = None
    tactile_trace = None
    if args.rtc:
        rtc_policy, rtc_profile = configure_rtc(args, policy, builder)
        print(json.dumps({"rtc_profile": rtc_profile}, ensure_ascii=False), flush=True)
    if args.live:
        robot: Any = G1DBridgeClient(
            network_interface=args.network_interface,
            enable_hardware=args.enable_hardware,
            endpoint=args.dds_bridge_endpoint,
            bridge_python=args.dds_bridge_python,
            startup_timeout=args.dds_bridge_startup_timeout,
            allow_aux_state_fallback=False,
            allow_hand_state_fallback=False,
            allow_static_chassis_fallback=args.allow_static_chassis_fallback,
            arms_only_with_static_hand_state=args.arms_only_with_static_hand_state,
            arm_transport=args.arm_transport,
            allow_static_aux_state=args.allow_static_aux_state,
            allow_static_hand_state_for_output=args.allow_static_hand_state_for_output,
        )
    else:
        robot = G1DBrainCoRobot(
            network_interface=args.network_interface,
            enable_hardware=False,
            connect_dds=False,
        )
    image_client = camera_config = None
    if args.live:
        from vla.g1d_image_client import G1DImageClient

        image_client = G1DImageClient(host=args.image_host)
        camera_config = image_client.get_cam_config()
        if args.tactile:
            tactile_observer = G1DTactileObserver(
                stale_after_ms=args.tactile_stale_after_ms,
                network_interface=args.network_interface,
            )
    if args.record_action_trajectories:
        action_trace = G1DActionTraceRecorder(
            output_root=args.action_trace_output_root,
            dataset_path=args.action_trace_dataset,
            source_hz=args.frequency,
            run_name=args.action_trace_run_name,
            execution_mode="rtc" if args.rtc else "synchronous",
        )
        print(json.dumps({"action_trace": "recording", "output_dir": str(action_trace.output_dir), "dataset": str(args.action_trace_dataset)}), flush=True)
    if args.tactile and args.record_tactile_trace and args.live:
        tactile_trace = G1DTactileTraceRecorder(args.tactile_trace_output_root, args.tactile_trace_run_name)
        print(json.dumps({"tactile_trace": "recording", "output_dir": str(tactile_trace.output_dir)}), flush=True)
    print(json.dumps({"mode": "ARMS_ONLY_HARDWARE" if args.enable_hardware and args.arms_only_with_static_hand_state else "HARDWARE" if args.enable_hardware else "SHADOW", "publishes": bool(args.enable_hardware), "rtc": bool(args.rtc), "rtc_profile": rtc_profile, "linear_interpolation": bool(args.linear_interpolation), "interpolation_seconds": args.interpolation_seconds if args.linear_interpolation else None, "hand_output_enabled": bool(args.enable_hardware and not args.arms_only_with_static_hand_state), "static_hand_state_for_output": bool(args.allow_static_hand_state_for_output), "arm_transport": args.arm_transport, "static_non_arm_fallback_allowed": bool(args.arms_only_with_static_hand_state or args.allow_static_aux_state), "static_chassis_fallback_allowed": bool(args.allow_static_chassis_fallback or args.allow_static_aux_state), "routes": {"arms": [0, 14], "hands": [26, 38], "record_only": [[14, 26], [38, 44]]}, "brainco_order": ["thumb", "thumb_aux", "index", "middle", "ring", "pinky"]}))
    if args.enable_hardware:
        robot.wait_for_remote_a_and_enable()
    try:
        if args.temporal_ensemble:
            from vla.g1d_joint_temporal_live import run
            return run(args, policy, builder, robot, image_client, camera_config)
        if args.rtc:
            assert rtc_policy is not None
            run_rtc_loop(
                args=args,
                policy=policy,
                rtc_policy=rtc_policy,
                builder=builder,
                robot=robot,
                image_client=image_client,
                camera_config=camera_config,
                action_trace=action_trace,
                tactile_observer=tactile_observer,
                tactile_trace=tactile_trace,
            )
            return 0
        count = 0
        source_interval_index = 0
        previous_terminal_action = None
        shadow_executor = G1DActionExecutor(
            source_hz=args.frequency,
            target_hz=args.controller_frequency,
            interpolate_hands=False,
        )
        motion_limiter = None
        adaptive_gated = None
        if args.motion_limit_strategy == "feedforward-dual":
            motion_limiter = G1DMotionLimiter(G1DMotionLimitConfig(
                slow_arm_velocity=args.slow_arm_velocity,
                slow_arm_acceleration=args.slow_arm_acceleration,
                fast_arm_velocity=args.fast_arm_velocity,
                fast_arm_acceleration=args.fast_arm_acceleration,
                fast_motion_threshold=args.fast_motion_threshold,
            ))
        while args.max_chunks == 0 or count < args.max_chunks:
            if args.synthetic_smoke:
                state = builder.build_state(arm_q=np.zeros(14), hand_q=np.zeros(12), body_q=np.zeros(35))
                images = synthetic_images()
                tactile = empty_tactile_snapshot()
            else:
                snapshot = robot.read_state(timeout=args.state_timeout)
                state = builder.build_state(
                    arm_q=snapshot.arm_q,
                    hand_q=snapshot.hand_q,
                    body_q=snapshot.body_q,
                    torso_height=snapshot.torso_height,
                    torso_qvel=snapshot.torso_qvel,
                    chassis_qvel=snapshot.chassis_qvel,
                )
                images = builder.build_images_from_client(
                    image_client,
                    camera_config,
                    timeout=args.image_timeout,
                    required_camera_keys=tuple(
                        policy.get_modality_config()["video"].modality_keys
                    ),
                )
                tactile = tactile_observer.snapshot() if tactile_observer is not None else empty_tactile_snapshot()
            if args.tactile:
                compact = compact_tactile(tactile.left_raw, tactile.right_raw, tactile.valid, tactile.age_ms, tactile.left_status, tactile.right_status)
                state = policy_state_with_tactile(state, compact)
            action_dict, _ = policy.get_action(policy_input(policy, state, images, args.task))
            predicted = action_chunk(action_dict)
            if args.adaptive_gated_smoothing:
                if adaptive_gated is None:
                    anchor_action = predicted[0].copy()
                    anchor_action[:14] = state[:14]
                    anchor_action[26:38] = state[26:38]
                    adaptive_gated = G1DAdaptiveGatedSmoother()
                    adaptive_gated.reset(anchor_action)
                adaptive_trajectory, adaptive_info = adaptive_gated.limit_chunk(
                    shadow_executor, predicted, horizon=args.execution_horizon
                )
            else:
                adaptive_trajectory = None
                adaptive_info = None
            if motion_limiter is not None and motion_limiter._position is None:
                anchor_action = predicted[0].copy()
                anchor_action[:14] = state[:14]
                anchor_action[26:38] = state[26:38]
                motion_limiter.reset(anchor_action)
            smoothing_info = None
            if args.ema_smoothing_alpha is not None:
                if previous_terminal_action is None:
                    anchor_action = predicted[0].copy()
                    anchor_action[:14] = state[:14]
                    anchor_action[26:38] = state[26:38]
                    anchor_source = "live_state"
                else:
                    anchor_action = previous_terminal_action
                    anchor_source = "previous_chunk_terminal"
                raw_first_jump = float(
                    np.max(np.abs(predicted[0, np.r_[0:14, 26:38]] - anchor_action[np.r_[0:14, 26:38]]))
                )
                predicted = exponential_smooth_action_chunk(
                    predicted, anchor_action, alpha=args.ema_smoothing_alpha
                )
                smoothing_info = {
                    "type": "ema",
                    "alpha": args.ema_smoothing_alpha,
                    "previous_weight": 1.0 - args.ema_smoothing_alpha,
                    "rate_hz": args.frequency,
                    "anchor": anchor_source,
                    "raw_first_jump_max": raw_first_jump,
                    "smoothed_first_jump_max": float(
                        np.max(np.abs(predicted[0, np.r_[0:14, 26:38]] - anchor_action[np.r_[0:14, 26:38]]))
                    ),
                }
                previous_terminal_action = predicted[
                    min(args.execution_horizon, len(predicted)) - 1
                ].copy()
            elif args.linear_interpolation:
                transition_frames = min(
                    args.execution_horizon,
                    max(1, int(np.ceil(args.interpolation_seconds * args.frequency))),
                )
                if previous_terminal_action is None:
                    anchor_action = predicted[0].copy()
                    anchor_action[:14] = state[:14]
                    anchor_action[26:38] = state[26:38]
                    anchor_source = "live_state"
                else:
                    anchor_action = previous_terminal_action
                    anchor_source = "previous_chunk_terminal"
                raw_first_jump = float(
                    np.max(np.abs(predicted[0, np.r_[0:14, 26:38]] - anchor_action[np.r_[0:14, 26:38]]))
                )
                predicted = blend_action_chunk_boundary(
                    predicted,
                    anchor_action,
                    transition_frames=transition_frames,
                )
                smoothing_info = {
                    "type": "linear",
                    "anchor": anchor_source,
                    "transition_frames": transition_frames,
                    "transition_seconds": args.interpolation_seconds,
                    "raw_first_jump_max": raw_first_jump,
                    "blended_first_jump_max": float(
                        np.max(np.abs(predicted[0, np.r_[0:14, 26:38]] - anchor_action[np.r_[0:14, 26:38]]))
                    ),
                }
                previous_terminal_action = predicted[
                    min(args.execution_horizon, len(predicted)) - 1
                ].copy()
            if not args.enable_hardware:
                # A live shadow is deliberately read-only: do not even issue an
                # action RPC to the bridge.  The exact 200 Hz commands are
                # generated locally for inspection only.
                if adaptive_trajectory is not None:
                    shadow_trajectory = adaptive_trajectory
                    limiter_info = adaptive_info
                elif motion_limiter is not None:
                    shadow_trajectory, limiter_info = motion_limiter.limit_chunk(
                        shadow_executor, predicted, horizon=args.execution_horizon
                    )
                else:
                    shadow_trajectory = shadow_executor.trajectory(
                        predicted, horizon=args.execution_horizon
                    )
                    limiter_info = {"strategy": "none"}
                terminal = shadow_trajectory.actions[-1]
                routes = [{
                    "arms": terminal[:14].copy(),
                    "left_hand": terminal[26:32].copy(),
                    "right_hand": terminal[32:38].copy(),
                }]
                trajectory_info = {**shadow_trajectory.diagnostics(), **limiter_info, "shadow_only": True}
            elif adaptive_trajectory is not None:
                routes = G1DActionExecutor.execute(robot, adaptive_trajectory)
                trajectory_info = {**adaptive_trajectory.diagnostics(), **(adaptive_info or {}), "hardware_adaptive_gated": True}
            elif action_trace is not None or tactile_trace is not None:
                if args.freeze_first_action:
                    raise ValueError("action trajectory recording cannot use --freeze-first-action")
                if predicted.shape[0] < args.execution_horizon:
                    raise ValueError(
                        f"predicted chunk has {predicted.shape[0]} frames, "
                        f"expected at least {args.execution_horizon}"
                    )
                action_trace.record_chunk(
                    chunk=count,
                    rtc_generation=count,
                    action_chunk=predicted[: args.execution_horizon],
                ) if action_trace is not None else None
                if tactile_trace is not None:
                    tactile_trace.record_chunk(chunk=count, action_chunk=predicted[: args.execution_horizon], timestamp_ns=time.time_ns())
                # Execute one exact 30 Hz source interval at a time so each
                # 16-frame synchronous prediction has a matching live feedback
                # sample.  This gives max_chunks * execution_horizon aligned
                # points for the model, feedback, and dataset-mean curves.
                latest_snapshot = snapshot
                routes = []
                executor = G1DActionExecutor(
                    source_hz=args.frequency,
                    target_hz=args.controller_frequency,
                    interpolate_hands=False,
                )
                for frame_index, start_action in enumerate(
                    predicted[: args.execution_horizon]
                ):
                    end_action = predicted[
                        min(frame_index + 1, args.execution_horizon - 1)
                    ]
                    action_trace.record(
                        step=source_interval_index,
                        rtc_generation=count,
                        model_action=start_action,
                        feedback_arm=latest_snapshot.arm_q,
                        feedback_hand=latest_snapshot.hand_q,
                    ) if action_trace is not None else None
                    if tactile_trace is not None:
                        tactile = tactile_observer.snapshot() if tactile_observer is not None else empty_tactile_snapshot()
                        compact = compact_tactile(tactile.left_raw, tactile.right_raw, tactile.valid, tactile.age_ms, tactile.left_status, tactile.right_status)
                        tactile_trace.record(chunk=count, frame=frame_index, timestamp_ns=time.time_ns(), model_action=start_action, feedback_arm=latest_snapshot.arm_q, feedback_hand=latest_snapshot.hand_q, tactile=tactile, compact=compact)
                    if hasattr(robot, "execute_action_interval"):
                        route, latest_snapshot, _ = robot.execute_action_interval(
                            start_action,
                            end_action,
                            source_hz=args.frequency,
                            target_hz=args.controller_frequency,
                            state_timeout=args.state_timeout,
                            interval_index=source_interval_index,
                            linear_interpolation=args.linear_interpolation,
                        )
                    else:
                        interval = executor.interval(
                            start_action,
                            end_action,
                            interval_index=source_interval_index,
                        )
                        route = executor.execute(robot, interval)[-1]
                    routes.append(route)
                    source_interval_index += 1
                trajectory_info = {
                    "source_frames": args.execution_horizon,
                    "source_hz": args.frequency,
                    "target_hz": args.controller_frequency,
                    "trace_execution": "one 30 Hz interval per model frame",
                }
            else:
                routes, trajectory_info = execute_action_chunk(
                    robot,
                    predicted,
                    source_frequency=args.frequency,
                    controller_frequency=args.controller_frequency,
                    horizon=args.execution_horizon,
                    freeze_first_action=args.freeze_first_action,
                    linear_interpolation=args.linear_interpolation,
                )
            route = routes[-1]
            diagnostics = robot.output_diagnostics() if hasattr(robot, "output_diagnostics") else {}
            result = {"chunk": count, "predicted_horizon": int(predicted.shape[0]), "executed_horizon": len(routes), "publish": args.enable_hardware, "freeze_first_action": args.freeze_first_action, "aux_state_fallback_used": snapshot.aux_state_fallback_used if args.live else False, "hand_state_fallback_used": snapshot.hand_state_fallback_used if args.live else False, "chassis_state_fallback_used": snapshot.chassis_state_fallback_used if args.live else False, "arms_minmax": [float(route["arms"].min()), float(route["arms"].max())], "left_hand": route["left_hand"].tolist(), "right_hand": route["right_hand"].tolist(), "record_only_dimensions": 18, "output_diagnostics": diagnostics}
            if args.debug_action_executor:
                result["action_executor"] = trajectory_info
                result["smoothing"] = smoothing_info
            print(json.dumps(result, ensure_ascii=False), flush=True)
            count += 1
    finally:
        if image_client is not None:
            image_client.close()
        if tactile_observer is not None:
            tactile_observer.close()
        robot.close()
        if action_trace is not None:
            try:
                trace_result = action_trace.finalize()
                print(json.dumps({"action_trace": "complete", **trace_result}), flush=True)
            except Exception as error:
                print(json.dumps({"action_trace": "failed", "error_type": type(error).__name__, "error": str(error), "raw_runtime_csv": str(action_trace.runtime_csv)}), flush=True)
        if tactile_trace is not None:
            try:
                trace_result = tactile_trace.finalize()
                print(json.dumps({"tactile_trace": "complete", **trace_result}), flush=True)
            except Exception as error:
                print(json.dumps({"tactile_trace": "failed", "error_type": type(error).__name__, "error": str(error), "output_dir": str(tactile_trace.output_dir)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
