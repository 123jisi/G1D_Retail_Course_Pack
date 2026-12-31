"""G1-D mobile-base/lift adapter backed by Unitree's official AgvClient API.

The public arrays intentionally match EAI Runtime's existing
``G1_Mobile_Lift_Controller`` contract, so ``teleop_hand_and_arm.py`` keeps its
controller mapping and episode schema.  Only the output transport changes:
commands are sent to a small C++ bridge using the same ``AgvClient::Move`` and
``AgvClient::HeightAdjust`` calls as Unitree's G1-D examples.
"""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import subprocess
import threading
import time

import logging_mp
from multiprocessing import Array

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Point32_
from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_


logger_mp = logging_mp.getLogger(__name__)

kTopicHeightState = "rt/hispeed_state"
kTopicG1MoveState = "rt/slamware_ros_sdk_server_node/odom"
kTopicUnitreeHandle = "rt/wirelesscontroller"


class G1_Mobile_Lift_Controller:
    """EAI-compatible controller with official G1-D AGV command transport."""

    def __init__(
        self,
        base_type,
        r3_controller,
        fps=30.0,
        Unit_Test=False,
        simulation_mode=False,
        filter_alpha=0.2,
        init_timeout=5.0,
    ):
        del filter_alpha
        if simulation_mode:
            raise ValueError("The official G1-D AgvClient bridge supports real hardware only.")
        if base_type not in ("mobile_lift", "lift"):
            raise ValueError(f"Unsupported G1-D base_type: {base_type}")
        if fps <= 0:
            raise ValueError("fps must be positive")

        self.base_type = base_type
        self.r3_controller = bool(r3_controller)
        self.fps = float(fps)
        self.Unit_Test = bool(Unit_Test)
        self.running = False
        self.init_state = True
        self.height_data_received = False
        self.move_data_received = base_type != "mobile_lift"
        self._last_height_time = 0.0
        self._last_move_time = 0.0
        self._sequence = 0
        self._state_timeout_logged = False
        self._write_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = False
        self._bridge = None

        self.g1_height_action_array_in = Array("d", 1, lock=True)
        self.g1_move_action_array_in = Array("d", 2, lock=True)
        self.g1_height_state_array_out = Array("d", 2, lock=True)
        self.g1_height_action_array_out = Array("d", 1, lock=True)
        self.g1_move_state_array_out = (
            Array("d", 2, lock=True) if base_type == "mobile_lift" else None
        )
        self.g1_move_action_array_out = (
            Array("d", 2, lock=True) if base_type == "mobile_lift" else None
        )
        self.unitree_handle_state_array_out = None

        ChannelFactoryInitialize(0)
        self.HeightState_subscriber = ChannelSubscriber(kTopicHeightState, Point32_)
        self.HeightState_subscriber.Init()
        self.G1MoveState_subscriber = None
        if base_type == "mobile_lift":
            self.G1MoveState_subscriber = ChannelSubscriber(kTopicG1MoveState, Odometry_)
            self.G1MoveState_subscriber.Init()

        self._state_thread = threading.Thread(
            target=self._subscribe_g1_mobilebase_state,
            name="g1d-aux-state",
            daemon=True,
        )
        self._state_thread.start()
        self._wait_for_state(float(init_timeout))

        if self.r3_controller:
            self.unitree_handle_state_array_out = Array("d", 5, lock=True)
            self.UnitreeHandleState_subscriber = ChannelSubscriber(
                kTopicUnitreeHandle, WirelessController_
            )
            self.UnitreeHandleState_subscriber.Init()
            self._handle_thread = threading.Thread(
                target=self._subscribe_unitree_handle_state,
                name="g1d-r3-state",
                daemon=True,
            )
            self._handle_thread.start()

        if not self.Unit_Test:
            self._start_official_bridge()
        self.running = True
        self._control_thread = threading.Thread(
            target=self.control_process,
            args=(base_type,),
            name="g1d-official-aux-control",
            daemon=True,
        )
        self._control_thread.start()
        atexit.register(self.close)
        self.init_state = False
        logger_mp.info(
            "G1-D mobile/lift ready: official AgvClient Move/HeightAdjust transport; "
            "250 ms bridge watchdog enabled."
        )

    @staticmethod
    def _bridge_path():
        override = os.environ.get("G1D_AUX_BRIDGE", "").strip()
        return Path(override) if override else Path(__file__).with_name("g1d_aux_control_bridge")

    def _start_official_bridge(self):
        bridge_path = self._bridge_path()
        if not bridge_path.is_file() or not os.access(bridge_path, os.X_OK):
            raise RuntimeError(f"Official G1-D aux bridge is missing or not executable: {bridge_path}")
        interface = os.environ.get("G1D_AUX_DDS_IFACE", "eth0").strip() or "eth0"
        self._bridge = subprocess.Popen(
            [str(bridge_path), interface],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        first_line = self._bridge.stdout.readline().strip()
        if not first_line.startswith("READY official_api=AgvClient"):
            self._bridge.terminate()
            raise RuntimeError(f"G1-D aux bridge failed to become ready: {first_line!r}")
        self._bridge.stdin.write("ENABLE G1D AUX CONTROL\n")
        self._bridge.stdin.flush()
        enabled_line = self._bridge.stdout.readline().strip()
        if enabled_line != "ENABLED":
            self._bridge.terminate()
            raise RuntimeError(f"G1-D aux bridge rejected enable handoff: {enabled_line!r}")
        self._bridge_log_thread = threading.Thread(
            target=self._forward_bridge_logs,
            name="g1d-aux-bridge-log",
            daemon=True,
        )
        self._bridge_log_thread.start()

    def _forward_bridge_logs(self):
        if self._bridge is None or self._bridge.stdout is None:
            return
        for line in self._bridge.stdout:
            line = line.strip()
            if line:
                logger_mp.info("[g1d_aux_bridge] %s", line)

    def _wait_for_state(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.height_data_received and self.move_data_received:
                return
            time.sleep(0.02)
        raise RuntimeError(
            "G1-D aux DDS state timeout: "
            f"height={self.height_data_received}, chassis={self.move_data_received}"
        )

    def _subscribe_unitree_handle_state(self):
        while not self._closed:
            message = self.UnitreeHandleState_subscriber.Read()
            if message is not None:
                with self.unitree_handle_state_array_out.get_lock():
                    self.unitree_handle_state_array_out[1] = message.lx
                    self.unitree_handle_state_array_out[0] = message.ly
                    self.unitree_handle_state_array_out[2] = message.rx
                    self.unitree_handle_state_array_out[3] = message.ry
                    self.unitree_handle_state_array_out[4] = message.keys
            time.sleep(0.01)

    def _subscribe_g1_mobilebase_state(self):
        while not self._closed:
            height_message = self.HeightState_subscriber.Read()
            if height_message is not None:
                with self.g1_height_state_array_out.get_lock():
                    self.g1_height_state_array_out[0] = height_message.y
                    self.g1_height_state_array_out[1] = height_message.z
                self._last_height_time = time.monotonic()
                self.height_data_received = True

            if self.G1MoveState_subscriber is not None:
                move_message = self.G1MoveState_subscriber.Read()
                if move_message is not None:
                    with self.g1_move_state_array_out.get_lock():
                        self.g1_move_state_array_out[0] = move_message.twist.twist.linear.x
                        self.g1_move_state_array_out[1] = move_message.twist.twist.angular.z
                    self._last_move_time = time.monotonic()
                    self.move_data_received = True
            time.sleep(0.01)

    def _write_bridge(self, line):
        if self.Unit_Test:
            return
        with self._write_lock:
            if self._bridge is None or self._bridge.poll() is not None:
                raise RuntimeError("Official G1-D aux bridge exited unexpectedly")
            self._bridge.stdin.write(line + "\n")
            self._bridge.stdin.flush()

    def control_process(self, base_type):
        period = 1.0 / self.fps
        try:
            while self.running and not self._closed:
                started = time.monotonic()
                with self.g1_height_action_array_in.get_lock():
                    height_command = float(self.g1_height_action_array_in[0])
                move_command = [0.0, 0.0]
                if base_type == "mobile_lift":
                    with self.g1_move_action_array_in.get_lock():
                        move_command = [
                            float(self.g1_move_action_array_in[0]),
                            float(self.g1_move_action_array_in[1]),
                        ]

                height_command = max(-1.0, min(1.0, height_command))
                move_command[0] = max(-0.30, min(0.30, move_command[0]))
                move_command[1] = max(-0.60, min(0.60, move_command[1]))
                if not self.state_is_fresh():
                    height_command = 0.0
                    move_command = [0.0, 0.0]
                    if not self._state_timeout_logged:
                        logger_mp.error(
                            "G1-D aux state became stale; base and lift commands forced to zero."
                        )
                        self._state_timeout_logged = True
                else:
                    self._state_timeout_logged = False

                with self.g1_height_action_array_out.get_lock():
                    self.g1_height_action_array_out[0] = height_command
                if self.g1_move_action_array_out is not None:
                    with self.g1_move_action_array_out.get_lock():
                        self.g1_move_action_array_out[:] = move_command

                self._sequence += 1
                self._write_bridge(
                    f"CMD {self._sequence} {move_command[0]:.8f} "
                    f"{move_command[1]:.8f} {height_command:.8f}"
                )
                time.sleep(max(0.0, period - (time.monotonic() - started)))
        except Exception as error:
            logger_mp.error("G1-D official aux control stopped: %s", error)
            self.running = False

    def ctrl_g1_height(self, target):
        with self.g1_height_action_array_in.get_lock():
            self.g1_height_action_array_in[0] = float(target)

    def ctrl_g1_move(self, target):
        if self.g1_move_action_array_in is None:
            return
        with self.g1_move_action_array_in.get_lock():
            self.g1_move_action_array_in[:] = [float(target[0]), float(target[1])]

    def state_is_fresh(self, max_age=0.5):
        now = time.monotonic()
        height_fresh = self._last_height_time > 0 and now - self._last_height_time <= max_age
        move_fresh = (
            self.base_type != "mobile_lift"
            or (self._last_move_time > 0 and now - self._last_move_time <= max_age)
        )
        return height_fresh and move_fresh

    def close(self):
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self.running = False
            if self._bridge is not None and self._bridge.poll() is None:
                try:
                    self._write_bridge("STOP")
                    self._write_bridge("QUIT")
                    self._bridge.wait(timeout=1.0)
                except Exception:
                    self._bridge.terminate()
                    try:
                        self._bridge.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        self._bridge.kill()
            logger_mp.info("G1-D mobile/lift controller closed with zero command.")
