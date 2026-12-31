"""Time-resample G1-D GR00T action chunks without changing their semantics."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from vla.g1d_observation_builder import (
    ACTION_DIM,
    ARM_SLICE,
    LEFT_HAND_SLICE,
    RIGHT_HAND_SLICE,
)

FIRST_ACTION_HOLD_SECONDS = 2.0
PUBLISHED_ACTION_SLICES = (ARM_SLICE, LEFT_HAND_SLICE, RIGHT_HAND_SLICE)
PUBLISHED_ACTION_INDICES = np.concatenate(
    [np.arange(target_slice.start, target_slice.stop) for target_slice in PUBLISHED_ACTION_SLICES]
)


def blend_action_chunk_boundary(
    chunk: Any, anchor_action: Any, *, transition_frames: int, process_hands: bool = False
) -> np.ndarray:
    """Blend arms only by default; retain hand commands without a ramp.

    Record-only EEF/body dimensions are left byte-for-byte unchanged.  The
    final transition frame reaches the model target exactly.
    """
    values = G1DActionExecutor._validate(chunk)
    anchor = np.asarray(anchor_action, dtype=np.float32)
    if anchor.shape != (ACTION_DIM,) or not np.all(np.isfinite(anchor)):
        raise ValueError(f"anchor action must be finite [{ACTION_DIM}], got {anchor.shape}")
    frames = min(int(transition_frames), len(values))
    if frames <= 0:
        raise ValueError("transition_frames must be positive")
    result = values.copy()
    alpha = (np.arange(1, frames + 1, dtype=np.float32) / np.float32(frames))[:, None]
    slices = PUBLISHED_ACTION_SLICES if process_hands else (ARM_SLICE,)
    for target_slice in slices:
        result[:frames, target_slice] = (
            anchor[target_slice][None, :] * (1.0 - alpha)
            + values[:frames, target_slice] * alpha
        )
    return result


def exponential_smooth_action_chunk(
    chunk: Any, previous_smoothed_action: Any, *, alpha: float, process_hands: bool = False
) -> np.ndarray:
    """Apply stateful EMA to arms; hands bypass it by default.

    ``previous_smoothed_action`` must be retained across policy chunks.  The
    record-only EEF/body dimensions are deliberately left unchanged.
    """
    values = G1DActionExecutor._validate(chunk)
    previous = np.asarray(previous_smoothed_action, dtype=np.float32)
    if previous.shape != (ACTION_DIM,) or not np.all(np.isfinite(previous)):
        raise ValueError(
            f"previous smoothed action must be finite [{ACTION_DIM}], got {previous.shape}"
        )
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError("EMA alpha must be finite and in (0, 1]")
    result = values.copy()
    prior = previous.copy()
    for frame in result:
        for target_slice in (PUBLISHED_ACTION_SLICES if process_hands else (ARM_SLICE,)):
            frame[target_slice] = (
                alpha * frame[target_slice] + (1.0 - alpha) * prior[target_slice]
            )
        prior = frame
    return result


@dataclass(frozen=True)
class G1DActionTrajectory:
    """Expanded action stream and evidence describing its timing contract."""

    actions: np.ndarray
    source_frames: int
    source_hz: float
    target_hz: float

    def diagnostics(self) -> dict[str, float | int | list[int]]:
        arms = self.actions[:, ARM_SLICE]
        return {
            "input_shape": [self.source_frames, ACTION_DIM],
            "generated_frames": int(len(self.actions)),
            "source_hz": self.source_hz,
            "target_hz": self.target_hz,
            "arm_min": float(np.min(arms)),
            "arm_max": float(np.max(arms)),
        }


@dataclass(frozen=True)
class G1DMotionLimitConfig:
    """Dual-regime arm limits; hand processing requires explicit legacy opt-in."""

    slow_arm_velocity: float = 0.25
    slow_arm_acceleration: float = 0.75
    fast_arm_velocity: float = 0.40
    fast_arm_acceleration: float = 1.50
    slow_hand_velocity: float = 0.25
    slow_hand_acceleration: float = 1.00
    fast_hand_velocity: float = 0.40
    fast_hand_acceleration: float = 1.50
    fast_motion_threshold: float = 0.12
    slow_ema_alpha: float = 0.12
    fast_ema_alpha: float = 0.42
    tracking_gain: float = 4.0
    # Explicit opt-in solely for reproducing the old hand-smoothing experiment.
    process_hands: bool = False


class G1DMotionLimiter:
    """Stateful causal limiter with a velocity feed-forward term.

    It uses a small causal EMA only to reject model jitter.  Sustained motion
    switches to a higher cap and larger EMA alpha, while feed-forward avoids
    the large lag caused by a position-only rate limiter.  State is retained
    across policy chunks; call ``reset`` with the live robot state before the
    first chunk (and after an intentional controller reset).

    By default, hands bypass the filter and motion integrator: original
    source-frame targets are held with only a 0..1 range guard.
    """

    def __init__(self, config: G1DMotionLimitConfig | None = None) -> None:
        self.config = config or G1DMotionLimitConfig()
        self._processed_indices = (
            PUBLISHED_ACTION_INDICES
            if self.config.process_hands
            else np.arange(ARM_SLICE.start, ARM_SLICE.stop)
        )
        self._position: np.ndarray | None = None
        self._velocity: np.ndarray | None = None
        self._previous_reference: np.ndarray | None = None

    def reset(self, anchor_action: Any) -> None:
        anchor = np.asarray(anchor_action, dtype=np.float32)
        if anchor.shape != (ACTION_DIM,) or not np.all(np.isfinite(anchor)):
            raise ValueError(f"anchor action must be finite [{ACTION_DIM}], got {anchor.shape}")
        self._position = anchor.copy()
        self._velocity = np.zeros(ACTION_DIM, dtype=np.float32)
        self._previous_reference = anchor.copy()

    def _adaptive_reference(self, source: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self._previous_reference is not None
        reference = source.copy()
        fast_source = np.zeros((len(source), ACTION_DIM), dtype=bool)
        previous = self._previous_reference.copy()
        signs = np.zeros(ACTION_DIM, dtype=np.int8)
        run_length = np.zeros(ACTION_DIM, dtype=np.int16)
        threshold = float(self.config.fast_motion_threshold)
        for frame_index, raw in enumerate(source):
            delta = raw - previous
            sign = np.sign(delta).astype(np.int8)
            sustained = (sign != 0) & (sign == signs) & (np.abs(delta) * 30.0 >= threshold)
            run_length = np.where(sustained, run_length + 1, 1)
            signs = sign
            fast = run_length >= 3
            alpha = np.where(fast, self.config.fast_ema_alpha, self.config.slow_ema_alpha).astype(np.float32)
            filtered = raw.copy()
            filtered[self._processed_indices] = (
                alpha[self._processed_indices] * raw[self._processed_indices]
                + (1.0 - alpha[self._processed_indices]) * previous[self._processed_indices]
            )
            reference[frame_index] = filtered
            fast_source[frame_index] = fast
            previous = filtered
        self._previous_reference = previous.copy()
        return reference, fast_source

    def limit_chunk(
        self, executor: "G1DActionExecutor", chunk: Any, *, horizon: int | None = None
    ) -> tuple[G1DActionTrajectory, dict[str, float | int | str | bool]]:
        source = executor._validate(chunk, horizon)
        if self._position is None:
            self.reset(source[0])
        assert self._position is not None and self._velocity is not None
        reference_source, fast_source = self._adaptive_reference(source)
        reference = executor.trajectory(reference_source).actions
        ticks = len(reference)
        source_index = np.minimum(
            (np.arange(ticks, dtype=np.float64) * executor.source_hz / executor.target_hz).astype(int),
            len(source) - 1,
        )
        fast = fast_source[source_index]
        dt = 1.0 / executor.target_hz
        limited = reference.copy()
        if not self.config.process_hands:
            # No hand EMA, rate/acceleration ramp, or interpolation even if an
            # old caller supplied interpolate_hands=True. Hold each original
            # source-frame command; apply only the official 0..1 range guard.
            limited[:, 26:38] = np.clip(source[source_index, 26:38], 0.0, 1.0)
        previous_reference = self._position.copy()
        max_speed = 0.0
        max_acceleration = 0.0
        for index, target in enumerate(reference):
            reference_velocity = (target - previous_reference) / dt
            previous_reference = target
            velocity_cap = np.full(ACTION_DIM, np.inf, dtype=np.float32)
            acceleration_cap = np.full(ACTION_DIM, np.inf, dtype=np.float32)
            arm_fast = fast[index, ARM_SLICE]
            velocity_cap[ARM_SLICE] = np.where(arm_fast, self.config.fast_arm_velocity, self.config.slow_arm_velocity)
            acceleration_cap[ARM_SLICE] = np.where(arm_fast, self.config.fast_arm_acceleration, self.config.slow_arm_acceleration)
            for hand_slice in (LEFT_HAND_SLICE, RIGHT_HAND_SLICE):
                hand_fast = fast[index, hand_slice]
                velocity_cap[hand_slice] = np.where(hand_fast, self.config.fast_hand_velocity, self.config.slow_hand_velocity)
                acceleration_cap[hand_slice] = np.where(hand_fast, self.config.fast_hand_acceleration, self.config.slow_hand_acceleration)
            desired_velocity = reference_velocity + self.config.tracking_gain * (target - self._position)
            desired_velocity[self._processed_indices] = np.clip(
                desired_velocity[self._processed_indices],
                -velocity_cap[self._processed_indices], velocity_cap[self._processed_indices],
            )
            velocity_delta = np.clip(
                desired_velocity[self._processed_indices] - self._velocity[self._processed_indices],
                -acceleration_cap[self._processed_indices] * dt,
                acceleration_cap[self._processed_indices] * dt,
            )
            self._velocity[self._processed_indices] += velocity_delta
            self._position[self._processed_indices] += self._velocity[self._processed_indices] * dt
            limited[index, self._processed_indices] = self._position[self._processed_indices]
            max_speed = max(max_speed, float(np.max(np.abs(self._velocity[self._processed_indices]))))
            max_acceleration = max(max_acceleration, float(np.max(np.abs(velocity_delta / dt))))
        trajectory = G1DActionTrajectory(limited, len(source), executor.source_hz, executor.target_hz)
        return trajectory, {
            "strategy": "feedforward-dual",
            "hand_postprocessing": self.config.process_hands,
            "hand_range_guard": "clip_0_1",
            "max_speed": max_speed,
            "max_acceleration": max_acceleration,
            "fast_source_frames": int(np.count_nonzero(np.any(fast_source[:, ARM_SLICE], axis=1))),
        }


@dataclass(frozen=True)
class G1DAdaptiveGatedConfig:
    """The verified offline B / ``adaptive_gated`` arm-only configuration."""

    quiet_hz: float = 0.5
    motion_hz: float = 2.5
    median_frames: int = 3
    trend_frames: int = 7
    feedforward_weight: float = 0.65
    feedforward_hz: float = 1.0
    tracking_gain: float = 6.0
    deadband_rad: float = 0.003
    arm_velocity: float = 0.4
    arm_acceleration: float = 1.5


class G1DAdaptiveGatedSmoother:
    """Causal live implementation of the archived B/adaptive-gated replay.

    Only arm targets are filtered and limited. Hand2 commands are source-frame
    holds with their existing 0..1 range guard; record-only slots are retained.
    State deliberately persists across model chunks.
    """

    def __init__(self, config: G1DAdaptiveGatedConfig | None = None) -> None:
        self.config = config or G1DAdaptiveGatedConfig()
        self._history: list[np.ndarray] = []
        self._filtered_history: list[np.ndarray] = []
        self._first: np.ndarray | None = None
        self._second: np.ndarray | None = None
        self._activation: np.ndarray | None = None
        self._position: np.ndarray | None = None
        self._velocity: np.ndarray | None = None
        self._feedforward: np.ndarray | None = None
        # The offline B replay emits one continuous 200-Hz clock over an
        # episode.  Keep this source-frame cursor so 16-frame chunks alternate
        # between 107 and 106 ticks (rather than rounding every chunk up).
        self._source_frames_processed = 0

    def reset(self, anchor_action: Any) -> None:
        anchor = np.asarray(anchor_action, dtype=np.float64)
        if anchor.shape != (ACTION_DIM,) or not np.all(np.isfinite(anchor)):
            raise ValueError(f"anchor action must be finite [{ACTION_DIM}], got {anchor.shape}")
        arms = anchor[ARM_SLICE].copy()
        self._history = []
        self._filtered_history = [arms.copy()]
        self._first = arms.copy()
        self._second = arms.copy()
        self._activation = np.zeros(len(arms), dtype=np.float64)
        self._position = arms.copy()
        self._velocity = np.zeros(len(arms), dtype=np.float64)
        self._feedforward = np.zeros(len(arms), dtype=np.float64)
        self._source_frames_processed = 0

    def _reference(self, source: np.ndarray, source_hz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._first is not None and self._second is not None and self._activation is not None
        cfg = self.config
        reference = source.copy()
        activation = np.zeros((len(source), 14), dtype=np.float64)
        trends = np.zeros_like(activation)
        for index, frame in enumerate(source):
            raw = np.asarray(frame[ARM_SLICE], dtype=np.float64)
            self._history.append(raw.copy())
            self._history = self._history[-max(cfg.trend_frames, cfg.median_frames):]
            median = np.median(np.stack(self._history[-cfg.median_frames:]), axis=0)
            history = np.stack(self._history)
            if len(history) >= 3:
                diffs = np.diff(history, axis=0)
                net = history[-1] - history[0]
                coherence = np.abs(net) / (np.sum(np.abs(diffs), axis=0) + 1e-8)
                slope = np.abs(net) / ((len(history) - 1) / source_hz)
                drive = np.clip((slope - 0.08) / 0.25, 0, 1) * np.clip((coherence - 0.3) / 0.4, 0, 1)
            else:
                drive = np.zeros(14, dtype=np.float64)
            self._activation += np.where(drive > self._activation, 0.45, 0.15) * (drive - self._activation)
            cutoff = cfg.quiet_hz + (cfg.motion_hz - cfg.quiet_hz) * self._activation
            alpha = 1.0 - np.exp(-2.0 * np.pi * cutoff / source_hz)
            self._first += alpha * (median - self._first)
            self._second += alpha * (self._first - self._second)
            self._filtered_history.append(self._second.copy())
            self._filtered_history = self._filtered_history[-cfg.trend_frames:]
            trend = (self._filtered_history[-1] - self._filtered_history[0]) / ((len(self._filtered_history) - 1) / source_hz)
            reference[index, ARM_SLICE] = self._second
            activation[index] = self._activation
            trends[index] = trend
        return reference, activation, trends

    def limit_chunk(
        self, executor: "G1DActionExecutor", chunk: Any, *, horizon: int | None = None
    ) -> tuple[G1DActionTrajectory, dict[str, float | int | str]]:
        # Do not route this through ``_validate``: it deliberately casts to
        # float32 for ordinary action execution, whereas B's reference and
        # limiter arithmetic is float64 in the archived open-loop replay.
        source = np.asarray(chunk, dtype=np.float64)
        if source.ndim != 2 or source.shape[1] != ACTION_DIM or not np.all(np.isfinite(source)):
            raise ValueError(f"action chunk must be finite [H,{ACTION_DIM}], got {source.shape}")
        frames = len(source) if horizon is None else min(int(horizon), len(source))
        if frames <= 0:
            raise ValueError("action horizon must select at least one source frame")
        source = source[:frames]
        if self._position is None:
            self.reset(source[0])
        assert self._position is not None and self._velocity is not None and self._feedforward is not None
        reference_source, activation, trends = self._reference(source, executor.source_hz)
        first_tick = int(np.ceil(self._source_frames_processed * executor.target_hz / executor.source_hz))
        self._source_frames_processed += len(source)
        final_tick = int(np.ceil(self._source_frames_processed * executor.target_hz / executor.source_hz))
        tick_index = np.arange(first_tick, final_tick, dtype=np.int64)
        source_position = tick_index * executor.source_hz / executor.target_hz - (self._source_frames_processed - len(source))
        source_index = np.minimum(np.floor(source_position).astype(np.int64), len(source) - 1)
        upper_index = np.minimum(source_index + 1, len(source) - 1)
        fraction = (source_position - source_index)[:, None]
        # The final source interval is held.  Therefore this never reads a
        # model action from the next replan before that replan is available.
        reference = source[source_index].copy()
        reference[:, ARM_SLICE] = (
            reference_source[source_index, ARM_SLICE] * (1.0 - fraction)
            + reference_source[upper_index, ARM_SLICE] * fraction
        )
        output = reference.copy()
        # B leaves Hand2 unfiltered; preserve source-frame holds and guard range.
        output[:, 26:38] = np.clip(source[source_index, 26:38], 0.0, 1.0)
        dt = 1.0 / executor.target_hz
        max_speed = 0.0
        max_acceleration = 0.0
        cfg = self.config
        for index, target in enumerate(reference[:, ARM_SLICE]):
            source_frame = source_index[index]
            error = target - self._position
            desired_ff = np.clip(trends[source_frame], -0.4, 0.4)
            self._feedforward += (1.0 - np.exp(-2.0 * np.pi * cfg.feedforward_hz * dt)) * (desired_ff - self._feedforward)
            gate = np.clip((np.abs(trends[source_frame]) - 0.04) / 0.18, 0, 1) * activation[source_frame]
            desired = cfg.tracking_gain * np.sign(error) * np.maximum(np.abs(error) - cfg.deadband_rad, 0.0)
            desired += cfg.feedforward_weight * gate * self._feedforward
            desired = np.clip(desired, -cfg.arm_velocity, cfg.arm_velocity)
            acceleration = np.clip((desired - self._velocity) / dt, -cfg.arm_acceleration, cfg.arm_acceleration)
            self._velocity += acceleration * dt
            self._position += self._velocity * dt
            output[index, ARM_SLICE] = self._position
            max_speed = max(max_speed, float(np.max(np.abs(self._velocity))))
            max_acceleration = max(max_acceleration, float(np.max(np.abs(acceleration))))
        return G1DActionTrajectory(output, len(source), executor.source_hz, executor.target_hz), {
            "strategy": "adaptive-gated",
            "quiet_hz": cfg.quiet_hz,
            "motion_hz": cfg.motion_hz,
            "feedforward_weight": cfg.feedforward_weight,
            "tracking_gain": cfg.tracking_gain,
            "deadband_rad": cfg.deadband_rad,
            "max_speed": max_speed,
            "max_acceleration": max_acceleration,
        }


class G1DActionExecutor:
    """Linearly resample published targets in a G1-D action chunk.

    Arms are always interpolated.  Hand2 targets are also interpolated when
    ``interpolate_hands`` is explicitly enabled.  The existing robot router
    still decides which dimensions are safe to publish; EEF/body dimensions
    remain record-only and unchanged.
    """

    def __init__(
        self,
        *,
        source_hz: float = 30.0,
        target_hz: float = 200.0,
        interpolate_hands: bool = False,
    ) -> None:
        self.source_hz = float(source_hz)
        self.target_hz = float(target_hz)
        self.interpolate_hands = bool(interpolate_hands)
        if not np.isfinite(self.source_hz) or self.source_hz <= 0.0:
            raise ValueError("source_hz must be positive and finite")
        if not np.isfinite(self.target_hz) or self.target_hz <= 0.0:
            raise ValueError("target_hz must be positive and finite")

    @staticmethod
    def _validate(chunk: Any, horizon: int | None = None) -> np.ndarray:
        values = np.asarray(chunk, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != ACTION_DIM or not np.all(np.isfinite(values)):
            raise ValueError(f"action chunk must be finite [H,{ACTION_DIM}], got {values.shape}")
        frames = len(values) if horizon is None else min(int(horizon), len(values))
        if frames <= 0:
            raise ValueError("action horizon must select at least one source frame")
        return values[:frames]

    def trajectory(self, chunk: Any, *, horizon: int | None = None) -> G1DActionTrajectory:
        source = self._validate(chunk, horizon)
        # A chunk consists of H sampled commands held for H / source_hz
        # seconds.  This yields ceil(H * target_hz / source_hz) 200-Hz ticks:
        # 16 source frames at 30 Hz become 107 target frames at 200 Hz.
        ticks = int(np.ceil(len(source) * self.target_hz / self.source_hz))
        sample_times = np.arange(ticks, dtype=np.float64) / self.target_hz
        source_position = sample_times * self.source_hz
        lower = np.minimum(np.floor(source_position).astype(np.int64), len(source) - 1)
        upper = np.minimum(lower + 1, len(source) - 1)
        fraction = (source_position - lower).astype(np.float32)
        result = source[lower].copy()
        interpolation_slices = PUBLISHED_ACTION_SLICES if self.interpolate_hands else (ARM_SLICE,)
        for target_slice in interpolation_slices:
            result[:, target_slice] = (
                source[lower, target_slice] * (1.0 - fraction[:, None])
                + source[upper, target_slice] * fraction[:, None]
            )
            # Float32 weighted sums can round outside their endpoint range,
            # even when both endpoints are identical and within joint limits.
            result[:, target_slice] = np.clip(
                result[:, target_slice],
                np.minimum(source[lower, target_slice], source[upper, target_slice]),
                np.maximum(source[lower, target_slice], source[upper, target_slice]),
            )
        return G1DActionTrajectory(result, len(source), self.source_hz, self.target_hz)

    def interval(
        self, start_action: Any, end_action: Any, *, interval_index: int = 0
    ) -> G1DActionTrajectory:
        """Expand one source-rate interval while preserving action semantics."""
        source = self._validate(np.stack((start_action, end_action), axis=0))
        interval_index = int(interval_index)
        if interval_index < 0:
            raise ValueError("interval_index must be non-negative")
        ratio = self.target_hz / self.source_hz
        first_tick = int(np.ceil(interval_index * ratio))
        final_tick = int(np.ceil((interval_index + 1) * ratio))
        ticks = final_tick - first_tick
        fraction = (
            np.arange(first_tick, final_tick, dtype=np.float64)
            / self.target_hz
            * self.source_hz
            - interval_index
        ).astype(np.float32)
        fraction = np.minimum(fraction, np.float32(1.0))
        result = np.repeat(source[0:1], ticks, axis=0)
        interpolation_slices = PUBLISHED_ACTION_SLICES if self.interpolate_hands else (ARM_SLICE,)
        for target_slice in interpolation_slices:
            result[:, target_slice] = (
                source[0, target_slice] * (1.0 - fraction[:, None])
                + source[1, target_slice] * fraction[:, None]
            )
            result[:, target_slice] = np.clip(
                result[:, target_slice],
                np.minimum(source[0, target_slice], source[1, target_slice]),
                np.maximum(source[0, target_slice], source[1, target_slice]),
            )
        return G1DActionTrajectory(result, 2, self.source_hz, self.target_hz)

    def freeze_first(self, chunk: Any, *, seconds: float = FIRST_ACTION_HOLD_SECONDS) -> G1DActionTrajectory:
        source = self._validate(chunk, horizon=1)
        seconds = float(seconds)
        if not np.isfinite(seconds) or seconds <= 0.0:
            raise ValueError("freeze duration must be positive and finite")
        ticks = int(np.ceil(seconds * self.target_hz))
        return G1DActionTrajectory(np.repeat(source, ticks, axis=0), 1, self.source_hz, self.target_hz)

    @staticmethod
    def execute(robot: Any, trajectory: G1DActionTrajectory) -> list[dict[str, np.ndarray]]:
        """Call the existing robot router once per target-frequency tick."""
        routes: list[dict[str, np.ndarray]] = []
        next_tick = time.monotonic()
        for action in trajectory.actions:
            routes.append(robot.execute_action(action))
            next_tick += 1.0 / trajectory.target_hz
            time.sleep(max(0.0, next_tick - time.monotonic()))
        return routes
