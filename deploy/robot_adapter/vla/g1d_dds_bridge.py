#!/usr/bin/env python3
"""Python 3.10 DDS worker for the Python 3.12 GR00T process."""

from __future__ import annotations

import argparse
import json
import signal
import threading
from typing import Any

import numpy as np
import zmq

from vla.g1d_brainco_robot import G1DBrainCoRobot, G1DStateSnapshot
from vla.g1d_action_executor import FIRST_ACTION_HOLD_SECONDS, G1DActionExecutor
from vla.g1d_observation_builder import split_action

HARDWARE_TOKEN = "PARENT CONFIRMED G1D GROOT ARMS HAND2"
ARMS_ONLY_HARDWARE_TOKEN = "PARENT CONFIRMED G1D GROOT ARMS ONLY"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network-interface", default="eno1")
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:5567")
    parser.add_argument("--enable-hardware", action="store_true")
    parser.add_argument(
        "--arm-transport",
        choices=("official-cpp", "python-lowcmd"),
        default="official-cpp",
        help="native official C++ example transport (default) or prior Python LowCmd comparison",
    )
    parser.add_argument(
        "--arms-only-with-static-hand-state",
        action="store_true",
        help="allow missing Hand2/height/odom state only for arm-sdk output; never create Hand2 command publishers",
    )
    parser.add_argument("--allow-aux-state-fallback", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--allow-static-aux-state",
        action="store_true",
        help="allow static height/odom input while keeping live Hand2 state and output enabled",
    )
    parser.add_argument(
        "--allow-static-hand-state-for-output",
        action="store_true",
        help="keep Hand2 commands enabled while temporarily using static Hand2 observation",
    )
    parser.add_argument("--allow-hand-state-fallback", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--allow-static-chassis-fallback",
        action="store_true",
        help="use [0, 0] only for missing chassis velocity; real height and Hand2 remain required",
    )
    parser.add_argument("--parent-confirmation", default="", help=argparse.SUPPRESS)
    parser.add_argument("--protocol-self-test", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def _local_endpoint(endpoint: str) -> str:
    if endpoint.startswith("tcp://127.0.0.1:") or endpoint.startswith("ipc:///tmp/"):
        return endpoint
    raise ValueError("DDS bridge endpoint must be loopback TCP or an ipc:///tmp path")


def _json_route(route: dict[str, np.ndarray]) -> dict[str, list[float]]:
    return {key: value.tolist() for key, value in route.items()}


def _json_state(state: G1DStateSnapshot) -> dict[str, Any]:
    return {
        "arm_q": state.arm_q.tolist(),
        "hand_q": state.hand_q.tolist(),
        "body_q": state.body_q.tolist(),
        "torso_height": state.torso_height,
        "torso_qvel": state.torso_qvel,
        "chassis_qvel": state.chassis_qvel.tolist(),
        "aux_state_fallback_used": state.aux_state_fallback_used,
        "hand_state_fallback_used": state.hand_state_fallback_used,
        "chassis_state_fallback_used": state.chassis_state_fallback_used,
    }


class _ProtocolSelfTestRobot:
    def read_state(self, timeout: float = 5.0) -> G1DStateSnapshot:
        del timeout
        return G1DStateSnapshot(
            arm_q=np.arange(14, dtype=np.float32),
            hand_q=np.arange(12, dtype=np.float32),
            body_q=np.arange(35, dtype=np.float32),
            torso_height=0.25,
            torso_qvel=-0.1,
            chassis_qvel=np.asarray((0.2, -0.3), dtype=np.float32),
        )

    def execute_action(self, action: Any) -> dict[str, np.ndarray]:
        return split_action(action)

    def output_diagnostics(self) -> dict[str, Any]:
        return {"protocol_self_test": True}

    def close(self) -> None:
        pass


def main() -> int:
    args = parse_args()
    endpoint = _local_endpoint(args.endpoint)
    expected_token = ARMS_ONLY_HARDWARE_TOKEN if args.arms_only_with_static_hand_state else HARDWARE_TOKEN
    if args.enable_hardware and args.parent_confirmation != expected_token:
        raise PermissionError("hardware bridge lacks the parent confirmation token")
    if args.arms_only_with_static_hand_state and not args.enable_hardware:
        raise ValueError("arms-only Hand2 fallback requires hardware mode")
    if args.allow_static_aux_state and args.arms_only_with_static_hand_state:
        raise ValueError("select either full Hand2 output with static aux state or arms-only mode")
    if args.allow_static_aux_state and not args.enable_hardware:
        raise ValueError("static auxiliary hardware mode requires --enable-hardware")
    if args.allow_static_hand_state_for_output and (
        not args.enable_hardware or args.arms_only_with_static_hand_state
    ):
        raise ValueError("static Hand2 observation output mode requires full hardware mode")
    if args.enable_hardware and args.allow_aux_state_fallback and not (
        args.arms_only_with_static_hand_state or args.allow_static_aux_state
    ):
        raise ValueError("hardware auxiliary fallback requires an explicit hardware fallback mode")
    if args.enable_hardware and args.allow_hand_state_fallback and not args.arms_only_with_static_hand_state:
        raise ValueError("hardware bridge cannot use Hand2 state fallback outside arms-only mode")
    if args.protocol_self_test and args.enable_hardware:
        raise ValueError("protocol self-test cannot enable hardware")

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda _signum, _frame: stop.set())

    robot: Any
    if args.protocol_self_test:
        robot = _ProtocolSelfTestRobot()
    else:
        robot = G1DBrainCoRobot(
            network_interface=args.network_interface,
            enable_hardware=args.enable_hardware,
            connect_dds=True,
            allow_aux_state_fallback=args.allow_aux_state_fallback or args.allow_static_aux_state,
            allow_hand_state_fallback=(
                args.allow_hand_state_fallback or args.allow_static_hand_state_for_output
            ),
            allow_static_chassis_fallback=args.allow_static_chassis_fallback,
            enable_hand_output=not args.arms_only_with_static_hand_state,
            allow_static_hand_state_for_output=args.allow_static_hand_state_for_output,
            arm_transport=args.arm_transport,
        )
    if args.enable_hardware:
        print("Validating complete live G1-D state before remote-A authorization...", flush=True)
        preflight = robot.read_state(timeout=8.0)
        if preflight.aux_state_fallback_used and not (
            args.arms_only_with_static_hand_state or args.allow_static_aux_state
        ):
            raise RuntimeError("hardware preflight unexpectedly used shadow state fallback")
        if preflight.hand_state_fallback_used and not (
            args.arms_only_with_static_hand_state
            or args.allow_static_hand_state_for_output
        ):
            raise RuntimeError("hardware preflight unexpectedly used Hand2 state fallback")
        if preflight.chassis_state_fallback_used and not (
            args.allow_static_chassis_fallback
            or args.arms_only_with_static_hand_state
            or args.allow_static_aux_state
        ):
            raise RuntimeError("hardware preflight unexpectedly used chassis state fallback")
        if preflight.chassis_state_fallback_used:
            print("G1-D hardware preflight: odom unavailable; using explicit static chassis qvel [0, 0].", flush=True)
        if args.arms_only_with_static_hand_state:
            preflight_message = "G1-D arms-only preflight passed; no Hand2 command publishers were created."
        elif args.allow_static_hand_state_for_output:
            preflight_message = (
                "G1-D full arm+Hand2 preflight passed with explicit static Hand2 "
                "observation fallback; model Hand2 commands remain enabled."
            )
        elif args.allow_static_aux_state:
            preflight_message = (
                "G1-D full arm+Hand2 preflight passed: missing height/odom uses "
                "explicit static observation; Hand2 commands remain enabled."
            )
        else:
            preflight_message = "G1-D complete hardware state preflight passed."
        print(preflight_message + " Remote A may now authorize official output.", flush=True)
        robot.wait_for_remote_a_and_enable()

    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, 200)
    socket.bind(endpoint)
    print(json.dumps({"dds_bridge": "ready", "endpoint": endpoint, "hardware": args.enable_hardware, "arm_transport": args.arm_transport}), flush=True)
    handoff_released = False
    try:
        while not stop.is_set():
            try:
                request: dict[str, Any] = socket.recv_json()
            except zmq.Again:
                if args.enable_hardware:
                    handoff_released |= not robot.arm_controller.is_handoff_active()
                continue
            try:
                operation = request.get("op")
                if args.enable_hardware:
                    handoff_released |= not robot.arm_controller.is_handoff_active()
                if operation == "ping":
                    response = {"ok": True, "hardware": args.enable_hardware}
                elif operation == "handoff_status":
                    response = {"ok": True, "released": handoff_released}
                elif operation == "action" and handoff_released:
                    response = {"ok": False, "error_type": "RemoteHandoffReleased",
                                "error": "physical remote A released control"}
                elif operation == "state":
                    state = robot.read_state(timeout=float(request.get("timeout", 5.0)))
                    response = {"ok": True, "state": _json_state(state)}
                elif operation == "action":
                    route = robot.execute_action(request["action"])
                    response = {
                        "ok": True,
                        "route": _json_route(route),
                        "output_diagnostics": robot.output_diagnostics(),
                    }
                elif operation in ("trajectory", "freeze_first_action"):
                    executor = G1DActionExecutor(
                        source_hz=float(request.get("source_hz", 30.0)),
                        target_hz=float(request.get("target_hz", 200.0)),
                        # Arm interpolation must not create a hand closing ramp.
                        interpolate_hands=False,
                    )
                    if operation == "trajectory":
                        trajectory = executor.trajectory(request["action_chunk"], horizon=request.get("horizon"))
                    else:
                        trajectory = executor.freeze_first(
                            request["action_chunk"], seconds=float(request.get("seconds", FIRST_ACTION_HOLD_SECONDS))
                        )
                    routes = executor.execute(robot, trajectory)
                    response = {
                        "ok": True,
                        "route": _json_route(routes[-1]),
                        "trajectory": trajectory.diagnostics(),
                        "output_diagnostics": robot.output_diagnostics(),
                    }
                elif operation == "interval":
                    executor = G1DActionExecutor(
                        source_hz=float(request.get("source_hz", 30.0)),
                        target_hz=float(request.get("target_hz", 200.0)),
                        interpolate_hands=False,
                    )
                    trajectory = executor.interval(
                        request["start_action"],
                        request["end_action"],
                        interval_index=int(request.get("interval_index", 0)),
                    )
                    routes = executor.execute(robot, trajectory)
                    state = robot.read_state(timeout=float(request.get("state_timeout", 5.0)))
                    response = {
                        "ok": True,
                        "route": _json_route(routes[-1]),
                        "state": _json_state(state),
                        "trajectory": trajectory.diagnostics(),
                        "output_diagnostics": robot.output_diagnostics(),
                    }
                elif operation == "diagnostics":
                    response = {"ok": True, "output_diagnostics": robot.output_diagnostics()}
                elif operation == "close":
                    response = {"ok": True}
                    stop.set()
                else:
                    raise ValueError(f"unknown bridge operation: {operation!r}")
            except Exception as error:
                response = {"ok": False, "error_type": type(error).__name__, "error": str(error)}
            socket.send_json(response)
    finally:
        robot.close()
        socket.close()
        context.term()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
