"""Read-only cache for BrainCo Revo2 tactile DDS JSON topics.

It creates no serial connection and no command publisher.  Raw status words are
preserved verbatim because historical recordings contain vendor 16-bit values.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import threading
import time
from typing import Any

import numpy as np

from vla.g1d_tactile_features import FINGER_NAMES

TOUCH_TOPICS = {"left": "rt/brainco/left/touch", "right": "rt/brainco/right/touch"}


@dataclass(frozen=True)
class TactileSnapshot:
    left_raw: np.ndarray
    right_raw: np.ndarray
    valid: np.ndarray
    age_ms: np.ndarray
    sequence: np.ndarray
    left_status: np.ndarray
    right_status: np.ndarray
    received_timestamp_ns: np.ndarray
    freshness: tuple[str, str]
    status_supported: np.ndarray
    status_ok: np.ndarray


def empty_tactile_snapshot() -> TactileSnapshot:
    side = _empty_side()
    return TactileSnapshot(
        left_raw=side["raw"].copy(), right_raw=side["raw"].copy(), valid=np.zeros(2, dtype=np.float32),
        age_ms=np.full(2, -1.0, dtype=np.float32), sequence=np.full(2, -1, dtype=np.int64),
        left_status=side["status"].copy(), right_status=side["status"].copy(),
        received_timestamp_ns=np.full(2, -1, dtype=np.int64), freshness=("no_sample", "no_sample"),
        status_supported=np.zeros(2, dtype=np.int64), status_ok=np.zeros(2, dtype=np.int64),
    )


def _empty_side() -> dict[str, Any]:
    return {"raw": np.zeros(60, dtype=np.float32), "valid": 0, "age_ms": -1.0, "sequence": -1,
            "status": np.full(5, 255, dtype=np.int64), "received_timestamp_ns": -1,
            "freshness": "no_sample", "status_supported": 0, "status_ok": 0}


def _parse(payload: dict[str, Any], side: str, received_timestamp_ns: int) -> dict[str, Any]:
    if payload.get("schema_version") != 1 or payload.get("side") != side:
        raise ValueError("unexpected tactile schema or side")
    fingers = payload.get("fingers")
    if not isinstance(fingers, list) or len(fingers) != 5:
        raise ValueError("tactile payload must have five fingers")
    raw: list[float] = []; statuses: list[int] = []
    for index, finger in enumerate(fingers):
        if not isinstance(finger, dict) or finger.get("index") != index:
            raise ValueError("tactile finger order mismatch")
        for key, width in (("normal_force", 3), ("tangential_force", 3), ("tangential_direction", 3), ("self_proximity", 2)):
            values = np.asarray(finger.get(key), dtype=np.float32)
            if values.shape != (width,) or not np.all(np.isfinite(values)):
                raise ValueError(f"invalid tactile {key}")
            raw.extend(values.tolist())
        mutual = float(finger.get("mutual_proximity"))
        if not np.isfinite(mutual):
            raise ValueError("invalid mutual_proximity")
        raw.append(mutual)
        status = finger.get("status")
        if isinstance(status, bool) or not isinstance(status, int):
            raise ValueError("tactile status must be int")
        statuses.append(status)
    sequence = payload.get("source_sequence", -1)
    if isinstance(sequence, bool) or not isinstance(sequence, int):
        sequence = -1
    return {"raw": np.asarray(raw, dtype=np.float32), "sequence": sequence,
            "status": np.asarray(statuses, dtype=np.int64), "received_timestamp_ns": received_timestamp_ns}


class G1DTactileObserver:
    def __init__(
        self,
        *,
        stale_after_ms: float = 500.0,
        poll_hz: float = 100.0,
        network_interface: str = "eno1",
        subscriber_factory=None,
    ) -> None:
        if stale_after_ms <= 0 or poll_hz <= 0:
            raise ValueError("stale_after_ms and poll_hz must be positive")
        if subscriber_factory is None:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
            from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

            # The G1-D state bridge runs in a separate Python process, so its
            # DDS participant cannot be reused here.  Tactile is read-only,
            # but its local Unitree SDK subscriber still needs its own factory.
            ChannelFactoryInitialize(0, networkInterface=network_interface)
            subscriber_factory = lambda topic: ChannelSubscriber(topic, String_)
        self.stale_after_ms = float(stale_after_ms); self.poll_hz = float(poll_hz)
        self._subscribers = {side: subscriber_factory(topic) for side, topic in TOUCH_TOPICS.items()}
        for subscriber in self._subscribers.values(): subscriber.Init()
        self._latest: dict[str, dict[str, Any] | None] = {"left": None, "right": None}
        self._last_sequence: dict[str, int | None] = {"left": None, "right": None}
        self._lock = threading.Lock(); self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="g1d-tactile-dds")
        self._thread.start()

    def poll_once(self) -> None:
        for side, subscriber in self._subscribers.items():
            message = subscriber.Read()
            if message is None: continue
            parsed = _parse(json.loads(message.data), side, time.time_ns())
            if parsed["sequence"] == self._last_sequence[side]: continue
            with self._lock:
                self._latest[side] = parsed; self._last_sequence[side] = parsed["sequence"]

    def _loop(self) -> None:
        while self._running:
            began = time.monotonic()
            try: self.poll_once()
            except Exception: pass
            time.sleep(max(0.0, 1.0 / self.poll_hz - (time.monotonic() - began)))

    def snapshot(self) -> TactileSnapshot:
        now = time.time_ns()
        with self._lock: latest = copy.deepcopy(self._latest)
        sides: list[dict[str, Any]] = []
        for side in ("left", "right"):
            item = latest[side]
            if item is None:
                sides.append(_empty_side()); continue
            age = max(0.0, (now - item["received_timestamp_ns"]) / 1_000_000.0)
            supported = int(np.all(np.isin(item["status"], (0, 1, 2, 255))))
            fresh = int(age <= self.stale_after_ms)
            sides.append({**item, "valid": fresh, "age_ms": age,
                          "freshness": "fresh" if fresh else "stale",
                          "status_supported": supported,
                          "status_ok": int(supported and np.all(item["status"] == 0))})
        return TactileSnapshot(
            left_raw=sides[0]["raw"], right_raw=sides[1]["raw"],
            valid=np.asarray([sides[0]["valid"], sides[1]["valid"]], dtype=np.float32),
            age_ms=np.asarray([sides[0]["age_ms"], sides[1]["age_ms"]], dtype=np.float32),
            sequence=np.asarray([sides[0]["sequence"], sides[1]["sequence"]], dtype=np.int64),
            left_status=sides[0]["status"], right_status=sides[1]["status"],
            received_timestamp_ns=np.asarray([sides[0]["received_timestamp_ns"], sides[1]["received_timestamp_ns"]], dtype=np.int64),
            freshness=(sides[0]["freshness"], sides[1]["freshness"]),
            status_supported=np.asarray([sides[0]["status_supported"], sides[1]["status_supported"]], dtype=np.int64),
            status_ok=np.asarray([sides[0]["status_ok"], sides[1]["status_ok"]], dtype=np.int64),
        )

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
