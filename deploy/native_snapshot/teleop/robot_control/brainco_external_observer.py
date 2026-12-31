"""Read-only BrainCo hand I/O observer for external command sources.

This adapter is used when Wuji is the only BrainCo command publisher.  It
subscribes to the official BrainCo command and state topics so the unchanged
Unitree episode writer can record both, but it never creates a publisher.
"""

from __future__ import annotations

import threading
import time

import logging_mp
import numpy as np
from unitree_sdk2py.core.channel import ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_

logger_mp = logging_mp.getLogger(__name__)

BRAINCO_DOF = 6
LEFT_COMMAND_TOPIC = "rt/brainco/left/cmd"
LEFT_STATE_TOPIC = "rt/brainco/left/state"
RIGHT_COMMAND_TOPIC = "rt/brainco/right/cmd"
RIGHT_STATE_TOPIC = "rt/brainco/right/state"


def _positions(message, field_name: str) -> np.ndarray:
    entries = getattr(message, field_name, None)
    if entries is None or len(entries) < BRAINCO_DOF:
        raise ValueError(f"BrainCo {field_name} must contain at least {BRAINCO_DOF} entries")
    values = np.asarray([entries[index].q for index in range(BRAINCO_DOF)], dtype=float)
    if values.shape != (BRAINCO_DOF,) or not np.all(np.isfinite(values)):
        raise ValueError(f"BrainCo {field_name} contains invalid positions")
    return values


class BraincoExternalCommandObserver:
    """Mirror external hand commands and feedback into recorder shared arrays."""

    def __init__(
        self,
        dual_hand_data_lock,
        dual_hand_state_array,
        dual_hand_action_array,
        fps: float = 100.0,
        subscriber_factory=ChannelSubscriber,
        autostart: bool = True,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        if dual_hand_data_lock is None or dual_hand_state_array is None or dual_hand_action_array is None:
            raise ValueError("recorder lock, state array and action array are required")

        self.fps = float(fps)
        self.dual_hand_data_lock = dual_hand_data_lock
        self.dual_hand_state_array = dual_hand_state_array
        self.dual_hand_action_array = dual_hand_action_array
        self._latest_state = {
            "left": np.zeros(BRAINCO_DOF, dtype=float),
            "right": np.zeros(BRAINCO_DOF, dtype=float),
        }
        self._latest_action = {
            "left": np.zeros(BRAINCO_DOF, dtype=float),
            "right": np.zeros(BRAINCO_DOF, dtype=float),
        }
        self._state_seen = {"left": False, "right": False}
        self._command_seen = {"left": False, "right": False}
        self._running = False

        self._left_state = subscriber_factory(LEFT_STATE_TOPIC, MotorStates_)
        self._right_state = subscriber_factory(RIGHT_STATE_TOPIC, MotorStates_)
        self._left_command = subscriber_factory(LEFT_COMMAND_TOPIC, MotorCmds_)
        self._right_command = subscriber_factory(RIGHT_COMMAND_TOPIC, MotorCmds_)
        for subscriber in (self._left_state, self._right_state, self._left_command, self._right_command):
            subscriber.Init()

        logger_mp.info(
            "BrainCo external-hand mode: read-only state/command observer enabled; "
            "no BrainCo command publisher is created."
        )
        if autostart:
            self._running = True
            self._thread = threading.Thread(target=self._run, name="brainco-external-observer", daemon=True)
            self._thread.start()

    def _publish_snapshot_to_recorder(self) -> None:
        state_data = np.concatenate((self._latest_state["left"], self._latest_state["right"]))
        action_data = np.concatenate((self._latest_action["left"], self._latest_action["right"]))
        with self.dual_hand_data_lock:
            self.dual_hand_state_array[:] = state_data
            self.dual_hand_action_array[:] = action_data

    def poll_once(self) -> None:
        messages = {
            ("left", "state"): self._left_state.Read(),
            ("right", "state"): self._right_state.Read(),
            ("left", "command"): self._left_command.Read(),
            ("right", "command"): self._right_command.Read(),
        }
        for (side, kind), message in messages.items():
            if message is None:
                continue
            if kind == "state":
                self._latest_state[side] = _positions(message, "states")
                self._state_seen[side] = True
                if not self._command_seen[side]:
                    self._latest_action[side] = self._latest_state[side].copy()
            else:
                self._latest_action[side] = _positions(message, "cmds")
                self._command_seen[side] = True
        self._publish_snapshot_to_recorder()

    def _run(self) -> None:
        period = 1.0 / self.fps
        while self._running:
            began = time.monotonic()
            try:
                self.poll_once()
            except Exception as error:
                logger_mp.warning(f"BrainCo external observer rejected a message: {error}")
            time.sleep(max(0.0, period - (time.monotonic() - began)))

    def close(self) -> None:
        self._running = False
        thread = getattr(self, "_thread", None)
        if thread is not None:
            thread.join(timeout=1.0)
