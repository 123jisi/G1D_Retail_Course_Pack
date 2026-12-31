"""Loopback client that owns the ABI-separated G1-D DDS worker process."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import zmq

from vla.g1d_brainco_robot import G1DStateSnapshot
from vla.g1d_action_executor import FIRST_ACTION_HOLD_SECONDS, G1DActionExecutor
from vla.g1d_dds_bridge import ARMS_ONLY_HARDWARE_TOKEN, HARDWARE_TOKEN


class RemoteHandoffReleased(RuntimeError):
    """The physical remote released hardware control."""


class G1DBridgeClient:
    def __init__(
        self,
        *,
        network_interface: str,
        enable_hardware: bool,
        endpoint: str,
        bridge_python: Path | str,
        startup_timeout: float = 120.0,
        protocol_self_test: bool = False,
        allow_aux_state_fallback: bool = False,
        allow_hand_state_fallback: bool = False,
        allow_static_chassis_fallback: bool = False,
        arms_only_with_static_hand_state: bool = False,
        arm_transport: str = "official-cpp",
        allow_static_aux_state: bool = False,
        allow_static_hand_state_for_output: bool = False,
    ) -> None:
        if not (endpoint.startswith("tcp://127.0.0.1:") or endpoint.startswith("ipc:///tmp/")):
            raise ValueError("DDS bridge endpoint must be local")
        self.endpoint = endpoint
        root = Path(__file__).resolve().parents[1]
        command = [
            str(bridge_python), "-B", str(Path(__file__).with_name("g1d_dds_bridge.py")),
            "--network-interface", network_interface, "--endpoint", endpoint,
            "--arm-transport", arm_transport,
        ]
        if enable_hardware:
            hardware_token = ARMS_ONLY_HARDWARE_TOKEN if arms_only_with_static_hand_state else HARDWARE_TOKEN
            command += ["--enable-hardware", "--parent-confirmation", hardware_token]
            if arms_only_with_static_hand_state:
                command += [
                    "--arms-only-with-static-hand-state",
                    "--allow-hand-state-fallback",
                    "--allow-aux-state-fallback",
                ]
            elif allow_static_aux_state:
                command += ["--allow-static-aux-state", "--allow-aux-state-fallback"]
            if allow_static_hand_state_for_output:
                command += ["--allow-static-hand-state-for-output"]
        elif allow_aux_state_fallback:
            command.append("--allow-aux-state-fallback")
        if not enable_hardware and allow_hand_state_fallback:
            command.append("--allow-hand-state-fallback")
        if allow_static_chassis_fallback:
            command.append("--allow-static-chassis-fallback")
        if protocol_self_test:
            command.append("--protocol-self-test")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = f"{root}{os.pathsep}{environment.get('PYTHONPATH', '')}".rstrip(os.pathsep)
        # The bridge owns DDS and can fail before its ZMQ endpoint exists.
        # Preserve its last lines so the parent reports the actual CycloneDDS,
        # state-preflight, or native-C++ cause rather than a bare exit code.
        self._bridge_output: deque[str] = deque(maxlen=80)
        self.process = subprocess.Popen(
            command,
            cwd=root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._output_reader = threading.Thread(target=self._drain_bridge_output, daemon=True)
        self._output_reader.start()
        self._closed = False
        self._last_output_diagnostics: dict[str, Any] = {}
        deadline = time.monotonic() + float(startup_timeout)
        while True:
            if self.process.poll() is not None:
                detail = "\n".join(self._bridge_output) or "(bridge produced no output)"
                raise RuntimeError(
                    "G1-D DDS bridge exited during startup with code "
                    f"{self.process.returncode}:\n{detail}"
                )
            try:
                response = self._request({"op": "ping"}, timeout=0.25)
                if bool(response.get("hardware")) != bool(enable_hardware):
                    raise RuntimeError("DDS bridge hardware mode does not match parent")
                break
            except TimeoutError:
                if time.monotonic() >= deadline:
                    self.process.terminate()
                    raise TimeoutError("G1-D DDS bridge did not become ready before startup timeout")
                time.sleep(0.1)

    def _drain_bridge_output(self) -> None:
        assert self.process.stdout is not None
        for raw_line in self.process.stdout:
            line = raw_line.rstrip()
            self._bridge_output.append(line)
            print(line, file=sys.stderr, flush=True)

    def _request(self, payload: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any]:
        context = zmq.Context.instance()
        socket = context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        milliseconds = max(1, int(timeout * 1000))
        socket.setsockopt(zmq.SNDTIMEO, milliseconds)
        socket.setsockopt(zmq.RCVTIMEO, milliseconds)
        socket.connect(self.endpoint)
        try:
            socket.send_json(payload)
            response = socket.recv_json()
        except zmq.Again as error:
            raise TimeoutError(f"DDS bridge request timed out: {payload.get('op')}") from error
        finally:
            socket.close()
        if response.get("error_type") == "RemoteHandoffReleased":
            raise RemoteHandoffReleased(response["error"])
        if not response.get("ok"):
            raise RuntimeError(
                f"DDS bridge {response.get('error_type', 'Error')}: {response.get('error', 'unknown error')}"
            )
        return response

    def handoff_released(self) -> bool:
        return bool(self._request({"op": "handoff_status"}, timeout=1.0)["released"])

    def read_state(self, timeout: float = 5.0) -> G1DStateSnapshot:
        state = self._request({"op": "state", "timeout": timeout}, timeout=timeout + 1.0)["state"]
        return G1DStateSnapshot(
            arm_q=np.asarray(state["arm_q"], dtype=np.float32),
            hand_q=np.asarray(state["hand_q"], dtype=np.float32),
            body_q=np.asarray(state["body_q"], dtype=np.float32),
            torso_height=float(state["torso_height"]),
            torso_qvel=float(state["torso_qvel"]),
            chassis_qvel=np.asarray(state["chassis_qvel"], dtype=np.float32),
            aux_state_fallback_used=bool(state.get("aux_state_fallback_used", False)),
            hand_state_fallback_used=bool(state.get("hand_state_fallback_used", False)),
            chassis_state_fallback_used=bool(state.get("chassis_state_fallback_used", False)),
        )

    def execute_action(self, action: Any) -> dict[str, np.ndarray]:
        response = self._request(
            {"op": "action", "action": np.asarray(action, dtype=np.float32).tolist()}, timeout=2.0
        )
        self._last_output_diagnostics = dict(response.get("output_diagnostics", {}))
        return {key: np.asarray(value, dtype=np.float32) for key, value in response["route"].items()}

    def execute_action_trajectory(
        self, action_chunk: Any, *, source_hz: float, target_hz: float, horizon: int,
        linear_interpolation: bool = False,
    ) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
        response = self._request(
            {
                "op": "trajectory",
                "action_chunk": np.asarray(action_chunk, dtype=np.float32).tolist(),
                "source_hz": float(source_hz),
                "target_hz": float(target_hz),
                "horizon": int(horizon),
                "linear_interpolation": bool(linear_interpolation),
            },
            timeout=max(5.0, float(horizon) / float(source_hz) + 3.0),
        )
        self._last_output_diagnostics = dict(response.get("output_diagnostics", {}))
        route = {key: np.asarray(value, dtype=np.float32) for key, value in response["route"].items()}
        frames = int(response["trajectory"]["generated_frames"])
        return [route] * frames, dict(response["trajectory"])

    def execute_action_interval(
        self,
        start_action: Any,
        end_action: Any,
        *,
        source_hz: float,
        target_hz: float,
        state_timeout: float = 5.0,
        interval_index: int = 0,
        linear_interpolation: bool = False,
    ) -> tuple[dict[str, np.ndarray], G1DStateSnapshot, dict[str, Any]]:
        """Execute one source interval and return its terminal live state."""
        response = self._request(
            {
                "op": "interval",
                "start_action": np.asarray(start_action, dtype=np.float32).tolist(),
                "end_action": np.asarray(end_action, dtype=np.float32).tolist(),
                "source_hz": float(source_hz),
                "target_hz": float(target_hz),
                "state_timeout": float(state_timeout),
                "interval_index": int(interval_index),
                "linear_interpolation": bool(linear_interpolation),
            },
            timeout=max(3.0, 1.0 / float(source_hz) + float(state_timeout) + 1.0),
        )
        self._last_output_diagnostics = dict(response.get("output_diagnostics", {}))
        route = {
            key: np.asarray(value, dtype=np.float32)
            for key, value in response["route"].items()
        }
        state = response["state"]
        snapshot = G1DStateSnapshot(
            arm_q=np.asarray(state["arm_q"], dtype=np.float32),
            hand_q=np.asarray(state["hand_q"], dtype=np.float32),
            body_q=np.asarray(state["body_q"], dtype=np.float32),
            torso_height=float(state["torso_height"]),
            torso_qvel=float(state["torso_qvel"]),
            chassis_qvel=np.asarray(state["chassis_qvel"], dtype=np.float32),
            aux_state_fallback_used=bool(state.get("aux_state_fallback_used", False)),
            hand_state_fallback_used=bool(state.get("hand_state_fallback_used", False)),
            chassis_state_fallback_used=bool(state.get("chassis_state_fallback_used", False)),
        )
        return route, snapshot, dict(response["trajectory"])

    def freeze_first_action(
        self, action_chunk: Any, *, source_hz: float, target_hz: float, seconds: float = FIRST_ACTION_HOLD_SECONDS
    ) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
        response = self._request(
            {
                "op": "freeze_first_action",
                "action_chunk": np.asarray(action_chunk, dtype=np.float32).tolist(),
                "source_hz": float(source_hz),
                "target_hz": float(target_hz),
                "seconds": float(seconds),
            },
            timeout=float(seconds) + 5.0,
        )
        self._last_output_diagnostics = dict(response.get("output_diagnostics", {}))
        route = {key: np.asarray(value, dtype=np.float32) for key, value in response["route"].items()}
        frames = int(response["trajectory"]["generated_frames"])
        return [route] * frames, dict(response["trajectory"])

    def output_diagnostics(self) -> dict[str, Any]:
        if self.process.poll() is None:
            response = self._request({"op": "diagnostics"}, timeout=2.0)
            self._last_output_diagnostics = dict(response.get("output_diagnostics", {}))
        return dict(self._last_output_diagnostics)

    def wait_for_remote_a_and_enable(self) -> None:
        # The worker does not bind its endpoint until it has received remote A.
        return None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.process.poll() is None:
            try:
                self._request({"op": "close"}, timeout=1.0)
            except Exception:
                pass
        try:
            self.process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5.0)
