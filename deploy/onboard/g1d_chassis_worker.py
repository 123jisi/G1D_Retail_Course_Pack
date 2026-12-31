#!/usr/bin/env python3
"""Onboard G1-D mobile/lift feedback & velocity control worker (run on robot PC2 via SSH).

Self-contained zero-hardcoding replacement for the onboard chassis worker:
- Wraps Unitree's installed G1_Mobile_Lift_Controller under /unitree/module/unitree_eai/xr_teleoperate
- --read-only skips the official AgvClient command bridge (Unit_Test=True, action_send=0)
- 250 ms parent command heartbeat timeout; EOF / STOP / error safely calls aux.close()
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time

CHASSIS_WARNING_S = 0.5
CHASSIS_ERROR_S = 2.0
HEIGHT_ERROR_S = 0.5


class NonBlockingStateReader:
    """Callback-backed wrapper around Unitree ChannelSubscriber so Read() never blocks."""

    def __init__(self, subscriber):
        self._sub = subscriber
        self._lock = threading.Lock()
        self._latest = None
        self._has_new = False

    def Init(self):
        def _callback(msg):
            with self._lock:
                self._latest = msg
                self._has_new = True

        self._sub.Init(_callback, 10)

    def Read(self):
        with self._lock:
            if not self._has_new:
                return None
            self._has_new = False
            return self._latest


def aux_diagnostics(aux) -> dict:
    now = time.monotonic()
    h_t = float(getattr(aux, "_last_height_time", 0.0) or 0.0)
    m_t = float(getattr(aux, "_last_move_time", 0.0) or 0.0)
    bridge = getattr(aux, "_bridge", None)
    st_thread = getattr(aux, "_state_thread", None)
    ct_thread = getattr(aux, "_control_thread", None)
    return {
        "running": bool(getattr(aux, "running", False)),
        "closed": bool(getattr(aux, "_closed", True)),
        "state_thread_alive": bool(st_thread.is_alive()) if st_thread is not None else False,
        "control_thread_alive": bool(ct_thread.is_alive()) if ct_thread is not None else False,
        "bridge_returncode": None if bridge is None else bridge.poll(),
        "height_age_s": round(now - h_t, 4) if h_t > 0.0 else float("inf"),
        "chassis_age_s": round(now - m_t, 4) if m_t > 0.0 else float("inf"),
    }


def assess_health(health: dict) -> dict:
    ages = [health["height_age_s"], health["chassis_age_s"]]
    if not all(math.isfinite(v) and v >= 0.0 for v in ages):
        raise RuntimeError(f"Invalid aux feedback ages: {health!r}")
    if (
        not health["running"]
        or health["closed"]
        or not health["state_thread_alive"]
        or not health["control_thread_alive"]
        or health["bridge_returncode"] is not None
    ):
        raise RuntimeError(f"Aux process/bridge stopped: {health!r}")
    if ages[0] > HEIGHT_ERROR_S:
        raise RuntimeError(f"Lift feedback stream lost >0.5s: {health!r}")
    if ages[1] > CHASSIS_ERROR_S:
        raise RuntimeError(f"Chassis feedback stream lost >2s: {health!r}")
    return {"usable": True, "chassis_delayed": ages[1] > CHASSIS_WARNING_S}


def main():
    parser = argparse.ArgumentParser(description="G1-D onboard chassis/lift feedback & velocity worker")
    parser.add_argument("--read-only", action="store_true", help="Do not launch AgvClient command bridge (action_send=0)")
    parser.add_argument("--iface", default=os.environ.get("G1D_AUX_DDS_IFACE", "eth0"), help="Onboard DDS interface")
    parser.add_argument(
        "--teleop-root",
        default=os.environ.get("G1D_TELEOP_ROOT", "/unitree/module/unitree_eai/xr_teleoperate"),
        help="Unitree onboard xr_teleoperate root",
    )
    args = parser.parse_args()

    sys.path.insert(0, args.teleop_root)
    os.chdir(os.path.join(args.teleop_root, "teleop"))

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    ChannelFactoryInitialize(0, args.iface)
    from teleop.robot_control import mobile_control as mobile

    original_sub = mobile.ChannelSubscriber
    mobile.ChannelSubscriber = (
        lambda topic, kind: NonBlockingStateReader(original_sub(topic, kind))
        if topic in (mobile.kTopicHeightState, mobile.kTopicG1MoveState)
        else original_sub(topic, kind)
    )

    stop = threading.Event()
    lock = threading.Lock()
    latest: dict = {}
    failure: list[str] = []

    def stdin_reader():
        try:
            for line in sys.stdin:
                msg = json.loads(line)
                if msg["op"] == "stop":
                    stop.set()
                    return
                if msg["op"] != "command":
                    raise ValueError(f"Unknown aux request: {msg.get('op')!r}")
                values = msg["values"]
                if (
                    len(values) != 3
                    or not all(math.isfinite(x) for x in values)
                    or any(abs(x) > bound + 1e-6 for x, bound in zip(values, (0.3, 0.6, 1.0)))
                ):
                    raise ValueError(f"Invalid aux command out of bounds: {values!r}")
                with lock:
                    latest.update(
                        values=list(values),
                        received_at=time.monotonic(),
                        sequence=msg["sequence"],
                    )
            stop.set()
        except Exception as exc:
            failure.append(repr(exc))
            stop.set()

    threading.Thread(target=stdin_reader, daemon=True).start()

    def report(kind: str, **kw):
        print("AUX_JSON " + json.dumps(dict(kind=kind, **kw), allow_nan=False), flush=True)

    aux = None
    delayed = False
    try:
        aux = mobile.G1_Mobile_Lift_Controller("mobile_lift", False, Unit_Test=args.read_only)
        report("ready", read_only=args.read_only, pid=os.getpid())
        while not stop.wait(0.02):
            now = time.monotonic()
            with lock:
                command = dict(latest)
            if command and now - command["received_at"] > 0.25:
                raise RuntimeError("Parent command heartbeat timeout >250ms")
            health = aux_diagnostics(aux)
            supervision = assess_health(health)
            if supervision["chassis_delayed"] != delayed:
                delayed = supervision["chassis_delayed"]
                report(
                    "warning" if delayed else "feedback_recovered",
                    message=(
                        "chassis feedback delayed; native mobile/lift zero-on-stale remains active"
                        if delayed
                        else "chassis feedback recovered"
                    ),
                    **health,
                )
            if command:
                aux.ctrl_g1_move(command["values"][:2])
                aux.ctrl_g1_height(command["values"][2])
            health = aux_diagnostics(aux)
            report(
                "state",
                t=now,
                **health,
                fresh=aux.state_is_fresh(),
                **supervision,
                height=list(aux.g1_height_state_array_out[:]),
                chassis=list(aux.g1_move_state_array_out[:]),
                sent=list(aux.g1_move_action_array_out[:]) + list(aux.g1_height_action_array_out[:]),
                read_only=args.read_only,
            )
        if failure:
            raise RuntimeError(failure[0])
    except Exception as exc:
        report("error", error=repr(exc))
        raise
    finally:
        if aux is not None:
            aux.close()
        report("stopped")


if __name__ == "__main__":
    main()
