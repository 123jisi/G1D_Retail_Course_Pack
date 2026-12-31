"""Ultra-low-speed, safety-bounded quintic pre-start homing to train35 initial pose.

No DDS/network imports. Intended to run inside pi05_deploy/native_worker.py only AFTER
operator remote-A authorization, while mobile/lift remains strictly locked at 0.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from g1d.ee_controller import G1DKinematics, vector

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_START_POSE_FILE = ROOT / 'trained_model/train_start_pose.json'
HARD_MAX_SPEED_RAD_S = 0.40


def load_train_start_pose(path: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    pose_path = Path(path or DEFAULT_START_POSE_FILE).expanduser().resolve(strict=True)
    data = json.loads(pose_path.read_text(encoding='utf-8'))
    arm14 = vector(data['arm14'], (14,), 'train start arm14').copy()
    hand12 = vector(data['hand12'], (12,), 'train start hand12').copy()
    if np.any(hand12 < 0.0) or np.any(hand12 > 1.0):
        raise ValueError('train start hand12 outside physical 0..1')
    return arm14, hand12


class SmoothHomingRamp:
    """Minimum-jerk quintic trajectory from measured_q14 to train35 start arm14."""

    def __init__(
        self,
        start_q14: np.ndarray,
        target_q14: np.ndarray,
        kin: G1DKinematics,
        *,
        max_speed_rad_s: float = 0.25,
        settle_seconds: float = 0.5,
        max_initial_delta_rad: float = 1.8,
        max_tracking_error_rad: float = 0.25,
        min_duration_s: float = 1.0,
    ):
        self.start = vector(start_q14, (14,), 'homing start q14').copy()
        self.target = vector(target_q14, (14,), 'homing target q14').copy()
        if np.any(self.target < kin.lower + 1e-4) or np.any(self.target > kin.upper - 1e-4):
            raise ValueError('homing target arm14 violates URDF joint bounds')
        if not np.isfinite(max_speed_rad_s) or not 0.0 < max_speed_rad_s <= HARD_MAX_SPEED_RAD_S:
            raise ValueError(f'home max speed must be in (0, {HARD_MAX_SPEED_RAD_S}] rad/s, got {max_speed_rad_s}')
        if not np.isfinite(settle_seconds) or settle_seconds < 0.0:
            raise ValueError('homing settle_seconds must be non-negative')
        if not np.isfinite(max_tracking_error_rad) or max_tracking_error_rad <= 0.0:
            raise ValueError('homing max_tracking_error_rad must be positive')

        self.delta = self.target - self.start
        self.max_delta_rad = float(np.max(np.abs(self.delta)))
        if self.max_delta_rad > max_initial_delta_rad:
            raise ValueError(
                f'homing initial joint delta {self.max_delta_rad:.3f} rad exceeds safe limit {max_initial_delta_rad:.3f} rad'
            )
        self.max_speed_rad_s = float(max_speed_rad_s)
        self.settle_seconds = float(settle_seconds)
        self.max_tracking_error_rad = float(max_tracking_error_rad)
        # Quintic s(u)=10u^3-15u^4+6u^5 has max derivative 1.875 at u=0.5.
        self.ramp_duration_s = max(float(min_duration_s), 1.875 * self.max_delta_rad / self.max_speed_rad_s)
        self.total_duration_s = self.ramp_duration_s + self.settle_seconds

    def target_at(self, elapsed_s: float) -> np.ndarray:
        if not np.isfinite(elapsed_s) or elapsed_s < -1e-6:
            raise ValueError('invalid homing elapsed time')
        u = min(1.0, max(0.0, float(elapsed_s) / self.ramp_duration_s))
        s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
        return self.start + s * self.delta

    def sample(self, elapsed_s: float, measured_q14: np.ndarray) -> tuple[np.ndarray, bool, float]:
        q_des = self.target_at(elapsed_s)
        measured = vector(measured_q14, (14,), 'measured q14 during homing')
        track_err = float(np.max(np.abs(measured - q_des)))
        if track_err > self.max_tracking_error_rad:
            raise RuntimeError(
                f'homing tracking error {track_err:.3f} rad exceeded {self.max_tracking_error_rad:.3f} rad safety limit'
            )
        done = float(elapsed_s) >= self.total_duration_s
        return q_des, done, track_err

    def summary(self) -> dict:
        return dict(
            max_delta_rad=round(self.max_delta_rad, 4),
            max_speed_rad_s=self.max_speed_rad_s,
            ramp_duration_s=round(self.ramp_duration_s, 3),
            settle_seconds=self.settle_seconds,
            total_duration_s=round(self.total_duration_s, 3),
            max_tracking_error_rad=self.max_tracking_error_rad,
            target_arm14=np.round(self.target, 4).tolist(),
        )
