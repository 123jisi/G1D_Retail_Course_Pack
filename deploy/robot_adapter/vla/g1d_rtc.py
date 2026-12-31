"""Experimental Real-Time Chunking support for G1-D GR00T.

The checkpoint processor owns the physical<->normalized action transform.  This
module deliberately reuses it so a previous physical G1-D action chunk is never
fed directly into the normalized diffusion action head.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

import numpy as np

from vla.g1d_observation_builder import ACTION_DIM


class RTCDeadlineMiss(RuntimeError):
    """Raised when a candidate arrives after its overlap window expired."""


def validate_rtc_config(*, horizon: int, overlap_steps: int, frozen_steps: int) -> None:
    horizon = int(horizon)
    overlap_steps = int(overlap_steps)
    frozen_steps = int(frozen_steps)
    trigger_step = horizon - overlap_steps
    if horizon < 2:
        raise ValueError("RTC horizon must be at least two")
    if not 1 <= overlap_steps < horizon:
        raise ValueError("RTC overlap must satisfy 1 <= overlap < horizon")
    if not 1 <= frozen_steps < overlap_steps:
        raise ValueError("RTC frozen steps must satisfy 1 <= frozen < overlap")
    if frozen_steps >= trigger_step:
        raise ValueError(
            "RTC requires frozen_steps < horizon - overlap_steps so the "
            "next inference can be triggered after every switch"
        )


def recommended_frozen_steps(latencies: Sequence[float], source_hz: float) -> tuple[int, float]:
    values = np.asarray(tuple(latencies), dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("RTC latency profile must contain finite samples")
    if np.any(values <= 0.0) or not np.isfinite(source_hz) or source_hz <= 0.0:
        raise ValueError("RTC latency samples and source_hz must be positive")
    p90 = float(np.percentile(values, 90))
    # One source-frame margin covers Python scheduling and image/state handoff.
    return int(math.ceil(p90 * float(source_hz))) + 1, p90


def chunk_to_action_dict(
    chunk: Any,
    *,
    action_keys: Sequence[str],
    action_widths: Sequence[int],
) -> dict[str, np.ndarray]:
    values = np.asarray(chunk, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != ACTION_DIM or not np.all(np.isfinite(values)):
        raise ValueError(f"previous RTC action must be finite [H,{ACTION_DIM}], got {values.shape}")
    if len(action_keys) != len(action_widths) or sum(action_widths) != ACTION_DIM:
        raise ValueError("RTC action-key contract does not total 44 dimensions")
    result: dict[str, np.ndarray] = {}
    cursor = 0
    for key, width in zip(action_keys, action_widths, strict=True):
        result[key] = values[None, :, cursor : cursor + int(width)].copy()
        cursor += int(width)
    return result


class G1DRTCPolicyAdapter:
    """Wire NVIDIA's low-level RTC primitive into a local ``Gr00tPolicy``."""

    def __init__(
        self,
        policy: Any,
        *,
        action_keys: Sequence[str],
        action_widths: Sequence[int],
        horizon: int = 16,
        overlap_steps: int = 5,
        frozen_steps: int = 4,
        ramp_rate: float = 6.0,
    ) -> None:
        validate_rtc_config(
            horizon=horizon, overlap_steps=overlap_steps, frozen_steps=frozen_steps
        )
        if not np.isfinite(ramp_rate) or ramp_rate <= 0.0:
            raise ValueError("RTC ramp rate must be positive and finite")
        self.policy = policy
        self.action_keys = tuple(action_keys)
        self.action_widths = tuple(int(v) for v in action_widths)
        self.horizon = int(horizon)
        self.overlap_steps = int(overlap_steps)
        self.frozen_steps = int(frozen_steps)
        self.ramp_rate = float(ramp_rate)

    @property
    def options(self) -> dict[str, int | float]:
        return {
            "action_horizon": self.horizon,
            "rtc_overlap_steps": self.overlap_steps,
            "rtc_frozen_steps": self.frozen_steps,
            "rtc_ramp_rate": self.ramp_rate,
        }

    def get_action(
        self, observation: dict[str, Any], previous_chunk: Any | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        started = time.perf_counter()
        if previous_chunk is None:
            action, info = self.policy.get_action(observation)
            return action, {**info, "rtc": False, "inference_seconds": time.perf_counter() - started}

        previous = chunk_to_action_dict(
            previous_chunk, action_keys=self.action_keys, action_widths=self.action_widths
        )
        if len(next(iter(previous.values()))) != 1:
            raise ValueError("G1-D RTC supports batch size one")

        # Keep this adapter local instead of patching Isaac-GR00T.  These are the
        # same processing steps as Gr00tPolicy._get_action, with the sole addition
        # of a physical previous action in VLAStepData.actions and model options.
        import torch
        from gr00t.data.types import MessageType
        from gr00t.policy.gr00t_policy import _rec_to_dtype

        if self.policy.strict:
            self.policy.check_observation(observation)
        unbatched = self.policy._unbatch_observation(observation)  # noqa: SLF001
        if len(unbatched) != 1:
            raise ValueError("G1-D RTC currently supports exactly one observation")

        processed_inputs = []
        states = []
        for batch_index, obs in enumerate(unbatched):
            step = self.policy._to_vla_step_data(obs)  # noqa: SLF001
            step.actions = {key: value[batch_index] for key, value in previous.items()}
            states.append(step.states)
            processed_inputs.append(
                self.policy.processor(
                    [{"type": MessageType.EPISODE_STEP.value, "content": step}]
                )
            )

        collated = self.policy.collate_fn(processed_inputs)
        collated = _rec_to_dtype(collated, dtype=torch.bfloat16)
        with torch.inference_mode():
            model_pred = self.policy.model.get_action(**collated, options=self.options)
        normalized_action = model_pred["action_pred"].float()
        batched_states = {
            key: np.stack([state[key] for state in states], axis=0)
            for key in self.policy.modality_configs["state"].modality_keys
        }
        decoded = self.policy.processor.decode_action(
            normalized_action.cpu().numpy(), self.policy.embodiment_tag, batched_states
        )
        action = {key: value.astype(np.float32) for key, value in decoded.items()}
        if self.policy.strict:
            self.policy.check_action(action)
        return action, {
            "rtc": True,
            "rtc_options": self.options,
            "inference_seconds": time.perf_counter() - started,
        }


@dataclass(frozen=True)
class RTCSwitch:
    old_generation: int
    new_generation: int
    switch_cursor: int
    inference_seconds: float
    arm_jump_max: float
    hand_jump_max: float


class RTCChunkScheduler:
    """Pure source-rate state machine for aligned asynchronous RTC chunks."""

    def __init__(self, *, horizon: int, overlap_steps: int, frozen_steps: int) -> None:
        validate_rtc_config(
            horizon=horizon, overlap_steps=overlap_steps, frozen_steps=frozen_steps
        )
        self.horizon = int(horizon)
        self.overlap_steps = int(overlap_steps)
        self.frozen_steps = int(frozen_steps)
        self.trigger_step = self.horizon - self.overlap_steps
        self.generation = -1
        self.cursor = 0
        self.current: np.ndarray | None = None
        self.triggered = False
        self.pending: tuple[np.ndarray, float] | None = None
        self.deadline_misses = 0
        self.switches = 0
        self.last_switch: RTCSwitch | None = None

    @staticmethod
    def _chunk(chunk: Any, horizon: int) -> np.ndarray:
        values = np.asarray(chunk, dtype=np.float32)
        if values.shape != (horizon, ACTION_DIM) or not np.all(np.isfinite(values)):
            raise ValueError(f"RTC chunk must be finite [{horizon},{ACTION_DIM}], got {values.shape}")
        return values.copy()

    def start(self, chunk: Any) -> None:
        if self.current is not None:
            raise RuntimeError("RTC scheduler is already started")
        self.current = self._chunk(chunk, self.horizon)
        self.generation = 0

    def should_trigger(self) -> bool:
        return (
            self.current is not None
            and not self.triggered
            and self.cursor == self.trigger_step
        )

    def mark_triggered(self) -> tuple[int, np.ndarray]:
        if not self.should_trigger() or self.current is None:
            raise RuntimeError("RTC inference can only trigger at the configured source cursor")
        self.triggered = True
        return self.generation, self.current.copy()

    def accept_candidate(
        self, *, base_generation: int, chunk: Any, inference_seconds: float
    ) -> None:
        if base_generation != self.generation or not self.triggered:
            raise RTCDeadlineMiss("stale RTC candidate generation")
        elapsed = self.cursor - self.trigger_step
        if elapsed >= self.overlap_steps:
            self.deadline_misses += 1
            raise RTCDeadlineMiss("RTC candidate arrived after the overlap deadline")
        if self.pending is not None:
            raise RuntimeError("RTC scheduler already has a pending candidate")
        if not np.isfinite(inference_seconds) or inference_seconds <= 0.0:
            raise ValueError("RTC inference duration must be positive and finite")
        self.pending = (self._chunk(chunk, self.horizon), float(inference_seconds))

    def maybe_switch(self) -> RTCSwitch | None:
        if self.pending is None or self.current is None:
            return None
        elapsed = self.cursor - self.trigger_step
        if elapsed < self.frozen_steps:
            return None
        if elapsed >= self.overlap_steps:
            self.deadline_misses += 1
            self.pending = None
            raise RTCDeadlineMiss("RTC candidate expired before it could be switched")
        candidate, duration = self.pending
        old_action = self.current[min(self.cursor, self.horizon - 1)]
        new_action = candidate[elapsed]
        old_generation = self.generation
        self.generation += 1
        self.current = candidate
        self.cursor = elapsed
        self.triggered = False
        self.pending = None
        self.switches += 1
        switch = RTCSwitch(
            old_generation=old_generation,
            new_generation=self.generation,
            switch_cursor=elapsed,
            inference_seconds=duration,
            arm_jump_max=float(np.max(np.abs(new_action[:14] - old_action[:14]))),
            hand_jump_max=float(np.max(np.abs(new_action[26:38] - old_action[26:38]))),
        )
        self.last_switch = switch
        return switch

    def interval(self) -> tuple[np.ndarray, np.ndarray]:
        if self.current is None:
            raise RuntimeError("RTC scheduler has no active chunk")
        if self.cursor >= self.horizon:
            raise RTCDeadlineMiss("RTC action chunk exhausted before a replacement was ready")
        return self.current[self.cursor].copy(), self.current[min(self.cursor + 1, self.horizon - 1)].copy()

    def advance(self) -> None:
        if self.current is None or self.cursor >= self.horizon:
            raise RuntimeError("cannot advance an exhausted RTC scheduler")
        self.cursor += 1

    def diagnostics(self) -> dict[str, int | bool | dict[str, float | int] | None]:
        switch = None
        if self.last_switch is not None:
            switch = {
                "old_generation": self.last_switch.old_generation,
                "new_generation": self.last_switch.new_generation,
                "switch_cursor": self.last_switch.switch_cursor,
                "inference_seconds": self.last_switch.inference_seconds,
                "arm_jump_max": self.last_switch.arm_jump_max,
                "hand_jump_max": self.last_switch.hand_jump_max,
            }
        return {
            "generation": self.generation,
            "cursor": self.cursor,
            "trigger_step": self.trigger_step,
            "triggered": self.triggered,
            "candidate_pending": self.pending is not None,
            "switches": self.switches,
            "deadline_misses": self.deadline_misses,
            "last_switch": switch,
        }
