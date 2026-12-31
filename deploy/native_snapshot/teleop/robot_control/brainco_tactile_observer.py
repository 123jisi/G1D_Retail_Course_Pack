"""Read-only BrainCo Revo2 Touch DDS observer for episode recording.

The BrainCo hand service owns the RS-485 devices and publishes JSON payloads
on ``rt/brainco/{left,right}/touch``.  This module only subscribes to those
topics; it never opens a serial device and never publishes a motor command.
"""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from typing import Any

import logging_mp
from unitree_sdk2py.core.channel import ChannelSubscriber
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

logger_mp = logging_mp.getLogger(__name__)

TOUCH_SCHEMA_VERSION = 1
TOUCH_TOPICS = {
    "left": "rt/brainco/left/touch",
    "right": "rt/brainco/right/touch",
}
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
VECTOR_WIDTHS = {
    "normal_force": 3,
    "tangential_force": 3,
    "tangential_direction": 3,
    "self_proximity": 2,
}


def _finite_number(value: Any, label: str) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    if not math.isfinite(float(value)):
        raise ValueError(f"{label} must be finite")
    return value


def validate_touch_payload(payload: dict[str, Any], expected_side: str) -> dict[str, Any]:
    """Validate and normalize one service-published tactile JSON payload."""
    if not isinstance(payload, dict):
        raise ValueError("touch payload must be an object")
    if payload.get("schema_version") != TOUCH_SCHEMA_VERSION:
        raise ValueError(f"unsupported touch schema: {payload.get('schema_version')!r}")
    if payload.get("side") != expected_side:
        raise ValueError(f"touch side mismatch: expected {expected_side!r}")

    sequence = payload.get("sequence")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise ValueError("touch sequence must be a non-negative integer")

    fingers = payload.get("fingers")
    if not isinstance(fingers, list) or len(fingers) != len(FINGER_NAMES):
        raise ValueError("touch payload must contain exactly five fingers")

    normalized_fingers = []
    for expected_index, finger in enumerate(fingers):
        if not isinstance(finger, dict) or finger.get("index") != expected_index:
            raise ValueError(f"invalid finger index at position {expected_index}")
        normalized = {"index": expected_index, "name": FINGER_NAMES[expected_index]}
        for field, width in VECTOR_WIDTHS.items():
            values = finger.get(field)
            if not isinstance(values, list) or len(values) != width:
                raise ValueError(f"finger {expected_index} {field} must have length {width}")
            normalized[field] = [
                _finite_number(value, f"finger {expected_index} {field}[{index}]")
                for index, value in enumerate(values)
            ]
        normalized["mutual_proximity"] = _finite_number(
            finger.get("mutual_proximity"), f"finger {expected_index} mutual_proximity"
        )
        status = finger.get("status")
        if isinstance(status, bool) or not isinstance(status, int):
            raise ValueError(f"finger {expected_index} status must be an integer")
        normalized["status"] = status
        normalized_fingers.append(normalized)

    return {
        "schema_version": TOUCH_SCHEMA_VERSION,
        "side": expected_side,
        "source_sequence": sequence,
        "fingers": normalized_fingers,
    }


def tactile_metadata() -> dict[str, Any]:
    return {
        "schema_version": TOUCH_SCHEMA_VERSION,
        "source": "brainco_hand_service DDS JSON",
        "source_rate_hz": 10,
        "finger_order": list(FINGER_NAMES),
        "fields": {
            "normal_force": 3,
            "tangential_force": 3,
            "tangential_direction": 3,
            "self_proximity": 2,
            "mutual_proximity": 1,
            "status": 1,
        },
        "units": "BrainCo SDK native values (not normalized)",
    }


class BraincoTactileObserver:
    """Cache fresh left/right tactile samples without controlling hardware."""

    def __init__(
        self,
        stale_after_ms: float = 500.0,
        poll_hz: float = 100.0,
        subscriber_factory=ChannelSubscriber,
        autostart: bool = True,
    ) -> None:
        if stale_after_ms <= 0 or poll_hz <= 0:
            raise ValueError("stale_after_ms and poll_hz must be positive")
        self.stale_after_ms = float(stale_after_ms)
        self.poll_hz = float(poll_hz)
        self._lock = threading.Lock()
        self._latest: dict[str, dict[str, Any] | None] = {"left": None, "right": None}
        self._last_sequence: dict[str, int | None] = {"left": None, "right": None}
        self._running = False
        self._subscribers = {
            side: subscriber_factory(topic, String_) for side, topic in TOUCH_TOPICS.items()
        }
        for subscriber in self._subscribers.values():
            subscriber.Init()
        logger_mp.info(
            "BrainCo tactile recording enabled: subscribing to left/right touch DDS; "
            "no serial or motor command publisher is created."
        )
        if autostart:
            self._running = True
            self._thread = threading.Thread(
                target=self._run, name="brainco-tactile-observer", daemon=True
            )
            self._thread.start()

    def poll_once(self) -> None:
        for side, subscriber in self._subscribers.items():
            message = subscriber.Read()
            if message is None:
                continue
            payload = validate_touch_payload(json.loads(message.data), side)
            sequence = payload["source_sequence"]
            if sequence == self._last_sequence[side]:
                continue
            now_ns = time.time_ns()
            payload["received_timestamp_ns"] = now_ns
            with self._lock:
                self._latest[side] = payload
                self._last_sequence[side] = sequence

    def _run(self) -> None:
        period = 1.0 / self.poll_hz
        while self._running:
            began = time.monotonic()
            try:
                self.poll_once()
            except Exception as error:
                logger_mp.warning(f"BrainCo tactile observer rejected a message: {error}")
            time.sleep(max(0.0, period - (time.monotonic() - began)))

    def snapshot(self) -> dict[str, dict[str, Any]]:
        now_ns = time.time_ns()
        result = {}
        with self._lock:
            latest = copy.deepcopy(self._latest)
        for side, sample in latest.items():
            if sample is None:
                result[f"{side}_ee"] = {
                    "schema_version": TOUCH_SCHEMA_VERSION,
                    "side": side,
                    "valid": False,
                    "reason": "no_sample",
                    "sample_age_ms": None,
                    "fingers": [],
                }
                continue
            age_ms = max(0.0, (now_ns - sample["received_timestamp_ns"]) / 1_000_000.0)
            statuses = [finger["status"] for finger in sample["fingers"]]
            sensor_status_supported = all(status in (0, 1, 2, 255) for status in statuses)
            sensor_status_ok = sensor_status_supported and all(status == 0 for status in statuses)
            sample["sample_age_ms"] = age_ms
            sample["valid"] = bool(age_ms <= self.stale_after_ms)
            sample["sensor_status_supported"] = sensor_status_supported
            sample["sensor_status_ok"] = sensor_status_ok
            if age_ms > self.stale_after_ms:
                sample["reason"] = "stale"
            elif not sensor_status_supported:
                sample["reason"] = "ok_with_unrecognized_sensor_status"
            elif not sensor_status_ok:
                sample["reason"] = "ok_with_sensor_warning"
            else:
                sample["reason"] = "ok"
            result[f"{side}_ee"] = sample
        return result

    def close(self) -> None:
        self._running = False
        thread = getattr(self, "_thread", None)
        if thread is not None:
            thread.join(timeout=1.0)
