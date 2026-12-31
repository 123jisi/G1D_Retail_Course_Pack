"""G1-D state transport with explicitly gated arm and optional Hand2 output."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "third_party" / "unitree_sdk2_python"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from vla.g1d_observation_builder import split_action  # noqa: E402

BRAINCO_AXIS_ORDER = ("thumb", "thumb_aux", "index", "middle", "ring", "pinky")
G1D_ARM_INDICES = tuple(range(15, 29))
G1D_BODY_DIM = 35

LOW_STATE_TOPIC = "rt/lowstate"
HAND_TOPICS = {
    "left": ("rt/brainco/left/cmd", "rt/brainco/left/state"),
    "right": ("rt/brainco/right/cmd", "rt/brainco/right/state"),
}
HEIGHT_STATE_TOPIC = "rt/hispeed_state"
CHASSIS_STATE_TOPIC = "rt/slamware_ros_sdk_server_node/odom"
# Calculated from the 28,823 recorded G1-D training frames.  These channels
# are static during this arm-only task; a shadow run may use them only when
# the robot does not broadcast the optional mobile-control DDS topics.
SHADOW_AUX_STATE_FALLBACK = (-0.0670880624, 0.0, 0.0, 0.0)
SHADOW_HAND_STATE_FALLBACK = (
    0.0, 0.70281927, 0.00452763, 0.05198973, 0.0, 0.0,
    0.12318905, 0.05102682, 0.12330774, 0.23906134, 0.270762, 0.25667727,
)


@dataclass(frozen=True)
class G1DStateSnapshot:
    arm_q: np.ndarray
    hand_q: np.ndarray
    body_q: np.ndarray
    torso_height: float
    torso_qvel: float
    chassis_qvel: np.ndarray
    aux_state_fallback_used: bool = False
    hand_state_fallback_used: bool = False
    chassis_state_fallback_used: bool = False


@dataclass(frozen=True)
class DDSBindings:
    initialize: Any
    publisher: Any
    subscriber: Any
    low_state_type: Any
    motor_cmds_type: Any
    motor_states_type: Any
    point_type: Any
    odometry_type: Any


def _load_dds_bindings() -> DDSBindings:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Point32_
    from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    return DDSBindings(
        initialize=ChannelFactoryInitialize,
        publisher=ChannelPublisher,
        subscriber=ChannelSubscriber,
        low_state_type=LowState_,
        motor_cmds_type=MotorCmds_,
        motor_states_type=MotorStates_,
        point_type=Point32_,
        odometry_type=Odometry_,
    )


class G1DBrainCoRobot:
    """Read all 77D live sources; publish only after explicit hardware enable.

    A live shadow instance creates DDS subscribers but no publisher and no arm
    controller.  This makes shadow mode useful with the real robot while still
    making command emission structurally impossible.
    """

    def __init__(
        self,
        *,
        network_interface: str,
        enable_hardware: bool = False,
        connect_dds: bool = True,
        allow_aux_state_fallback: bool = False,
        allow_hand_state_fallback: bool = False,
        allow_static_chassis_fallback: bool = False,
        enable_hand_output: bool = True,
        allow_static_hand_state_for_output: bool = False,
        arm_transport: str = "official-cpp",
        dds_bindings: DDSBindings | None = None,
        arm_controller_factory: Any | None = None,
    ) -> None:
        self.enable_hardware = bool(enable_hardware)
        self.connect_dds = bool(connect_dds)
        self.allow_aux_state_fallback = bool(allow_aux_state_fallback)
        self.allow_hand_state_fallback = bool(allow_hand_state_fallback)
        self.allow_static_chassis_fallback = bool(allow_static_chassis_fallback)
        self.enable_hand_output = bool(enable_hand_output)
        self.allow_static_hand_state_for_output = bool(allow_static_hand_state_for_output)
        self.arm_transport = str(arm_transport)
        if self.arm_transport not in ("official-cpp", "python-lowcmd"):
            raise ValueError(f"unsupported G1-D arm transport: {self.arm_transport}")
        # Height/chassis are observation-only channels and are independent of
        # the BrainCo command path.  A caller may explicitly use their static
        # training-time values while still requiring live Hand2 state below.
        if (
            self.enable_hardware
            and self.allow_hand_state_fallback
            and self.enable_hand_output
            and not self.allow_static_hand_state_for_output
        ):
            raise ValueError("Hand2 output cannot use Hand2 state fallback")
        if self.allow_static_hand_state_for_output and not (
            self.enable_hardware and self.enable_hand_output and self.allow_hand_state_fallback
        ):
            raise ValueError(
                "static Hand2 state for output requires hardware Hand2 output and hand fallback"
            )
        if self.enable_hardware and not self.connect_dds:
            raise ValueError("hardware output requires a DDS connection")

        self.arm_controller: Any | None = None
        self.hand_publishers: dict[str, Any] = {}
        self._hand_write_count = {"left": 0, "right": 0}
        self._hand_write_failures = {"left": 0, "right": 0}
        self.hand_subscribers: dict[str, Any] = {}
        self.lowstate_subscriber: Any | None = None
        self.height_subscriber: Any | None = None
        self.chassis_subscriber: Any | None = None
        self._last_lowstate: Any | None = None
        self._last_height: Any | None = None
        self._last_chassis: Any | None = None
        self._last_hand: dict[str, Any | None] = {"left": None, "right": None}
        self._state_lock = threading.Lock()
        self._dds: DDSBindings | None = None

        if not self.connect_dds:
            return

        self._dds = dds_bindings or _load_dds_bindings()
        self._dds.initialize(0, networkInterface=network_interface)
        self.lowstate_subscriber = self._subscriber(
            LOW_STATE_TOPIC, self._dds.low_state_type, self._on_lowstate
        )
        # Callback readers never block the bridge request.  Subscribe even in
        # shadow fallback mode so live auxiliary state is preferred whenever
        # the robot publishes it.
        self.height_subscriber = self._subscriber(
            HEIGHT_STATE_TOPIC, self._dds.point_type, self._on_height
        )
        self.chassis_subscriber = self._subscriber(
            CHASSIS_STATE_TOPIC, self._dds.odometry_type, self._on_chassis
        )
        for side, (_, state_topic) in HAND_TOPICS.items():
            self.hand_subscribers[side] = self._subscriber(
                state_topic,
                self._dds.motor_states_type,
                lambda message, side=side: self._on_hand(side, message),
            )

        if self.enable_hardware:
            native_cpp_hand_output = (
                self.enable_hand_output
                and self.arm_transport == "official-cpp"
                and arm_controller_factory is None
            )
            if self.enable_hand_output and not native_cpp_hand_output:
                for side, (command_topic, _) in HAND_TOPICS.items():
                    publisher = self._dds.publisher(command_topic, self._dds.motor_cmds_type)
                    publisher.Init()
                    self.hand_publishers[side] = publisher
            if arm_controller_factory is None:
                if self.arm_transport == "official-cpp":
                    # For the decisive comparison, Python sends only 14D q
                    # targets over a local pipe.  Native unitree_sdk2 C++ owns
                    # the complete official LowCmd/DDS packet and A handoff.
                    from teleop.robot_control.g1d_official_cpp_arm_controller import (
                        G1DOfficialCppArmController,
                    )

                    self.arm_controller = G1DOfficialCppArmController(
                        network_interface=network_interface,
                        enable_hand_output=self.enable_hand_output,
                    )
                else:
                    from teleop.robot_control.g1d_lowcmd_arm_controller import (
                        G1DLowCmdArmController,
                    )

                    self.arm_controller = G1DLowCmdArmController()
            else:
                self.arm_controller = arm_controller_factory()

    def _subscriber(self, topic: str, message_type: Any, handler: Any) -> Any:
        assert self._dds is not None
        subscriber = self._dds.subscriber(topic, message_type)
        subscriber.Init(handler, 1)
        return subscriber

    def _on_lowstate(self, message: Any) -> None:
        with self._state_lock:
            self._last_lowstate = message

    def _on_height(self, message: Any) -> None:
        with self._state_lock:
            self._last_height = message

    def _on_chassis(self, message: Any) -> None:
        with self._state_lock:
            self._last_chassis = message

    def _on_hand(self, side: str, message: Any) -> None:
        with self._state_lock:
            self._last_hand[side] = message

    def read_state(self, timeout: float = 5.0) -> G1DStateSnapshot:
        """Return a complete live snapshot matching the training-time 77D state."""
        if not self.connect_dds or self.lowstate_subscriber is None:
            raise RuntimeError("DDS readers are not connected")
        timeout = float(timeout)
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("state timeout must be positive and finite")
        deadline = time.monotonic() + timeout

        while True:
            with self._state_lock:
                lowstate = self._last_lowstate
                height_message = self._last_height
                chassis_message = self._last_chassis
                hand_messages = dict(self._last_hand)

            missing = []
            if lowstate is None:
                missing.append(LOW_STATE_TOPIC)
            if height_message is None and not self.allow_aux_state_fallback:
                missing.append(HEIGHT_STATE_TOPIC)
            if chassis_message is None and not (
                self.allow_aux_state_fallback or self.allow_static_chassis_fallback
            ):
                missing.append(CHASSIS_STATE_TOPIC)
            for side, message in hand_messages.items():
                if message is None and not self.allow_hand_state_fallback:
                    missing.append(HAND_TOPICS[side][1])
            if not missing:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"incomplete G1-D observation; missing DDS topics: {', '.join(missing)}")
            time.sleep(0.01)

        motor_state = lowstate.motor_state
        if len(motor_state) < 29:
            raise RuntimeError(f"G1-D LowState requires at least 29 motors, got {len(motor_state)}")
        body = np.zeros(G1D_BODY_DIM, dtype=np.float32)
        available = min(len(motor_state), G1D_BODY_DIM)
        body[:available] = [motor_state[index].q for index in range(available)]

        hands = np.asarray(SHADOW_HAND_STATE_FALLBACK, dtype=np.float32).copy()
        hand_fallback_used = False
        for offset, side in ((0, "left"), (6, "right")):
            message = hand_messages[side]
            if message is None:
                if not self.allow_hand_state_fallback:
                    raise AssertionError("missing Hand2 state escaped the DDS timeout guard")
                hand_fallback_used = True
                continue
            states = message.states
            if len(states) < 6:
                raise RuntimeError(f"BrainCo {side} state requires six axes, got {len(states)}")
            hands[offset:offset + 6] = [states[index].q for index in range(6)]

        height_fallback_used = height_message is None
        chassis_fallback_used = chassis_message is None
        if height_fallback_used and not self.allow_aux_state_fallback:
            raise AssertionError("missing height state escaped the DDS timeout guard")
        if chassis_fallback_used and not (
            self.allow_aux_state_fallback or self.allow_static_chassis_fallback
        ):
            raise AssertionError("missing chassis state escaped the DDS timeout guard")
        height_value, qvel_value, chassis_x, chassis_yaw = SHADOW_AUX_STATE_FALLBACK
        height = height_message
        chassis = chassis_message.twist.twist if chassis_message is not None else None
        snapshot = G1DStateSnapshot(
            arm_q=body[list(G1D_ARM_INDICES)].copy(),
            hand_q=hands,
            body_q=body,
            torso_height=float(height.y) if height is not None else height_value,
            torso_qvel=float(height.z) if height is not None else qvel_value,
            chassis_qvel=np.asarray(
                (chassis.linear.x, chassis.angular.z) if chassis is not None else (chassis_x, chassis_yaw),
                dtype=np.float32,
            ),
            aux_state_fallback_used=height_fallback_used or (
                chassis_fallback_used and self.allow_aux_state_fallback
            ),
            hand_state_fallback_used=hand_fallback_used,
            chassis_state_fallback_used=chassis_fallback_used,
        )
        for name, values in (
            ("arm_q", snapshot.arm_q), ("hand_q", snapshot.hand_q),
            ("body_q", snapshot.body_q), ("chassis_qvel", snapshot.chassis_qvel),
        ):
            if not np.all(np.isfinite(values)):
                raise RuntimeError(f"non-finite values in live {name}")
        if not np.isfinite(snapshot.torso_height) or not np.isfinite(snapshot.torso_qvel):
            raise RuntimeError("non-finite live torso state")
        return snapshot

    def wait_for_remote_a_and_enable(self) -> None:
        if not self.enable_hardware or self.arm_controller is None:
            raise RuntimeError("remote-A handoff is unavailable without hardware mode")
        self.arm_controller.wait_for_remote_a_and_enable()

    @staticmethod
    def _brainco_command(values: np.ndarray) -> Any:
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_

        command = MotorCmds_()
        command.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(6)]
        for index, value in enumerate(values):
            command.cmds[index].q = float(np.clip(value, 0.0, 1.0))
            command.cmds[index].dq = 1.0
        return command

    def execute_action(self, action: Any) -> dict[str, np.ndarray]:
        route = split_action(action)
        if not self.enable_hardware:
            return route
        assert self.arm_controller is not None
        self.arm_controller.ctrl_dual_arm(route["arms"], np.zeros(14, dtype=np.float32))
        # Arms-only hardware mode intentionally constructs no Hand2 command
        # publisher.  This permits diagnosing arm inference when the Hand2
        # state service is down, without commanding either hand.
        # The second physical A press clears the controller handoff.
        if not self.enable_hand_output or not self.arm_controller.is_handoff_active():
            return route
        if hasattr(self.arm_controller, "ctrl_dual_hand"):
            self.arm_controller.ctrl_dual_hand(route["left_hand"], route["right_hand"])
        else:
            for side, values in (
                ("left", route["left_hand"]), ("right", route["right_hand"])
            ):
                if self.hand_publishers[side].Write(self._brainco_command(values)):
                    self._hand_write_count[side] += 1
                else:
                    self._hand_write_failures[side] += 1
        return route

    def output_diagnostics(self) -> dict[str, Any]:
        if self.arm_controller is None:
            return {"hardware": False}
        return {
            "hardware": True,
            "hand_output_enabled": self.enable_hand_output,
            "static_hand_state_for_output": self.allow_static_hand_state_for_output,
            "hand2_write_count": dict(self._hand_write_count),
            "hand2_write_failures": dict(self._hand_write_failures),
            **self.arm_controller.output_diagnostics(),
        }

    def close(self) -> None:
        if self.arm_controller is not None:
            self.arm_controller.close()
        subscribers = [
            self.lowstate_subscriber,
            self.height_subscriber,
            self.chassis_subscriber,
            *self.hand_subscribers.values(),
        ]
        for subscriber in subscribers:
            if subscriber is not None and hasattr(subscriber, "Close"):
                subscriber.Close()
