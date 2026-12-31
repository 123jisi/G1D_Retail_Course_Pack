#!/usr/bin/env python3
"""Run the clean 26D π0.5 G1-D policy through the existing hardware bridge.

This is deliberately separate from ``eval_g1d_groot.py``.  It consumes the
same raw 77D live observation and three RGB camera streams, while the π0.5
server applies the clean ``[0:14] + [26:38]`` contract internally and returns
a publisher-compatible 44D chunk.  Only the existing arm/Hand2 routes are
ever published; FK/body fields remain zero and record-only.

Default operation is LIVE SHADOW: no DDS command publisher is created.  Real
output requires both --enable-hardware and an exact confirmation phrase.
Hardware mode is intentionally limited to a short, guarded trial.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OPENPI_CLIENT = Path("/home/sl/groot/openpi_g1d_pi05/packages/openpi-client/src")
UNITREE_ROOT = Path("/home/sl/groot/unitree_lerobot")
for entry in (ROOT, UNITREE_ROOT, OPENPI_CLIENT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from openpi_client.websocket_client_policy import WebsocketClientPolicy  # noqa: E402
from vla.g1d_action_executor import G1DActionExecutor  # noqa: E402
from vla.g1d_bridge_client import G1DBridgeClient  # noqa: E402
from vla.g1d_image_client import G1DImageClient  # noqa: E402
from vla.g1d_observation_builder import ACTION_DIM, G1DObservationBuilder  # noqa: E402


TASK = "Grasp the bread horizontally then lift"
EXECUTABLE = np.r_[0:14, 26:38]
ARM = np.arange(14)
HAND = np.arange(14, 26)
HARDWARE_CONFIRMATION = "ENABLE G1D PI05 ARMS HAND2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", type=int, default=8000)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--network-interface", default="eno1")
    parser.add_argument("--image-host", default="192.168.123.164")
    parser.add_argument("--dds-bridge-endpoint", default="tcp://127.0.0.1:5568")
    parser.add_argument("--dds-bridge-python", type=Path, default=Path("/home/sl/miniconda3/envs/g1d-xr-teleop/bin/python"))
    parser.add_argument("--dds-bridge-startup-timeout", type=float, default=120.0)
    parser.add_argument("--state-timeout", type=float, default=5.0)
    parser.add_argument("--image-timeout", type=float, default=8.0)
    parser.add_argument("--frequency", type=float, default=30.0)
    parser.add_argument("--controller-frequency", type=float, default=200.0)
    parser.add_argument("--live", action="store_true", help="read real G1-D cameras and DDS state")
    parser.add_argument("--enable-hardware", action="store_true", help="publish only after exact confirmation")
    parser.add_argument("--confirm", default="", help=argparse.SUPPRESS)
    parser.add_argument("--max-chunks", type=int, default=1, help="hardware is capped at five chunks; default is one")
    parser.add_argument("--execution-horizon", type=int, default=1, help="source frames per chunk; hardware maximum is eight")
    parser.add_argument("--arm-transport", choices=("official-cpp", "python-lowcmd"), default="official-cpp")
    return parser.parse_args()


def _validate_action(chunk: Any, snapshot: Any, *, hardware: bool,
                     check_first_arm_jump: bool = True, warnings_only: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    warning_messages = []
    def report(message, exception=RuntimeError):
        if warnings_only:warning_messages.append(message)
        else:raise exception(('refusing hardware: ' if exception is RuntimeError else '')+message)
    values = np.asarray(chunk, dtype=np.float32)
    if values.ndim != 2 or values.shape != (30, ACTION_DIM) or not np.all(np.isfinite(values)):
        raise ValueError(f"π0.5 server must return finite [30,{ACTION_DIM}] actions, got {values.shape}")
    if not np.array_equal(values[:, 14:26], np.zeros_like(values[:, 14:26])) or not np.array_equal(values[:, 38:44], np.zeros_like(values[:, 38:44])):
        raise ValueError("clean π0.5 output must leave all 18 record-only action dimensions exactly zero")
    compact = values[:, EXECUTABLE]
    if np.any(compact[:, HAND] < 0.0) or np.any(compact[:, HAND] > 1.0):
        raise ValueError("Hand2 output is outside physical [0,1] command range")
    if np.max(np.abs(compact[:, ARM])) > 3.0:
        report("arm output exceeds conservative absolute 3 rad guard", ValueError)
    live = np.concatenate((snapshot.arm_q, snapshot.hand_q)).astype(np.float32)
    first_jump = np.abs(compact[0] - live)
    frame_delta = np.abs(np.diff(compact, axis=0))
    diagnostic = {
        "first_arm_jump_max": float(np.max(first_jump[ARM])),
        "first_hand_jump_max": float(np.max(first_jump[HAND])),
        "within_arm_step_max": float(np.max(frame_delta[:, ARM])),
        "within_hand_step_max": float(np.max(frame_delta[:, HAND])),
    }
    # These are guards, not smoothing. They make the known residual π0.5
    # oscillation fail closed instead of reaching the robot.
    if hardware:
        if check_first_arm_jump and diagnostic["first_arm_jump_max"] > 0.08:
            report(f"first arm jump {diagnostic['first_arm_jump_max']:.4f} > 0.0800 rad")
        if diagnostic["first_hand_jump_max"] > 0.15:
            report(f"first Hand2 jump {diagnostic['first_hand_jump_max']:.4f} > 0.1500")
        if diagnostic["within_arm_step_max"] > 0.05:
            report(f"intra-chunk arm step {diagnostic['within_arm_step_max']:.4f} > 0.0500 rad")
        if diagnostic["within_hand_step_max"] > 0.15:
            report(f"intra-chunk Hand2 step {diagnostic['within_hand_step_max']:.4f} > 0.1500")
    if warnings_only:diagnostic['warnings']=warning_messages
    return values, diagnostic


def main(args=None, *, runtime=None) -> int:
    """Reuse this live loop with an explicit external policy/runtime adapter.

    CLI defaults and the original pi05 path remain unchanged without runtime.
    The external adapter owns its protocol, validation, limits and logging;
    observation construction, trajectory execution and hardware routes stay here.
    """
    args = parse_args() if args is None else args
    if not args.live:
        raise ValueError("π0.5 G1-D adapter only supports --live; use the offline evaluator for dataset inference")
    if runtime is not None:
        runtime.open(args)  # Check model contract before creating any publisher.
    if runtime is None and args.max_chunks <= 0:
        raise ValueError("--max-chunks must be positive; unbounded π0.5 hardware execution is forbidden")
    if args.execution_horizon <= 0 or args.execution_horizon > 8:
        raise ValueError("--execution-horizon must be in [1,8]")
    if runtime is None and args.enable_hardware and args.max_chunks > 5:
        raise ValueError("hardware mode is capped at five chunks per launch")
    if runtime is None and args.enable_hardware:
        confirmation = args.confirm or input(f"Type exactly '{HARDWARE_CONFIRMATION}' to enable hardware: ").strip()
        if confirmation != HARDWARE_CONFIRMATION:
            raise PermissionError("hardware confirmation did not match")
    robot = G1DBridgeClient(
        network_interface=args.network_interface,
        enable_hardware=args.enable_hardware,
        endpoint=args.dds_bridge_endpoint,
        bridge_python=args.dds_bridge_python,
        startup_timeout=args.dds_bridge_startup_timeout,
        # The clean policy ignores FK/body/height/chassis state. The bridge
        # still reads live arm+Hand2; no static hand state is allowed.
        allow_aux_state_fallback=True,
        allow_hand_state_fallback=False,
        arm_transport=args.arm_transport,
        **(runtime.bridge_options(args) if runtime is not None else {}),
    )
    camera: G1DImageClient | None = None
    try:
        camera = G1DImageClient(host=args.image_host)
        camera_config = camera.get_cam_config()
        builder = G1DObservationBuilder()
        policy = runtime if runtime is not None else WebsocketClientPolicy(host=args.policy_host, port=args.policy_port)
        executor = G1DActionExecutor(source_hz=args.frequency, target_hz=args.controller_frequency)
        print(json.dumps({"mode": "HARDWARE" if args.enable_hardware else "SHADOW", "policy_server": f"{args.policy_host}:{args.policy_port}", "contract": "raw77 -> exec26 -> raw44 publisher", "max_chunks": args.max_chunks, "execution_horizon": args.execution_horizon, "record_only_dimensions": 18}), flush=True)
        indices = itertools.count() if runtime is not None and args.max_chunks == 0 else range(args.max_chunks)
        for chunk_index in indices:
            if runtime is not None:runtime.begin(chunk_index)
            snapshot = robot.read_state(timeout=args.state_timeout)
            state = builder.build_state(
                arm_q=snapshot.arm_q, hand_q=snapshot.hand_q, body_q=snapshot.body_q,
                torso_height=snapshot.torso_height, torso_qvel=snapshot.torso_qvel,
                chassis_qvel=snapshot.chassis_qvel,
            )
            images = builder.build_images_from_client(
                camera, camera_config, timeout=args.image_timeout,
                required_camera_keys=("head_left", "left_wrist", "right_wrist"),
            )
            observation = {"images": images, "state": state, "prompt": args.task}
            if runtime is None:
                result = policy.infer(observation)
                action, guards = _validate_action(result["actions"], snapshot, hardware=args.enable_hardware)
                trajectory = executor.trajectory(action, horizon=args.execution_horizon)
            else:
                result = runtime.infer(observation, robot)
                trajectory, guards = runtime.prepare(result, robot, executor, _validate_action)
            routes = executor.execute(robot, trajectory)
            route = routes[-1]
            if runtime is not None:runtime.executed(trajectory, guards, robot)
            print(json.dumps({"chunk": chunk_index, "publish": args.enable_hardware, "source_frames": args.execution_horizon, "controller_ticks": len(routes), "guard": guards, "arms_minmax": [float(route["arms"].min()), float(route["arms"].max())], "left_hand": route["left_hand"].tolist(), "right_hand": route["right_hand"].tolist(), "output_diagnostics": robot.output_diagnostics()}), flush=True)
    finally:
        if camera is not None:
            camera.close()
        robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
