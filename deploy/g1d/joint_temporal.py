"""Direct joint-space temporal ensemble & intra-chunk smoothing for Delta-Joint Pi0.5.

Blends overlapping H30 absolute arm14 trajectories in joint space without running
inverse kinematics, using smooth arrival/expiration ramps and exponential age decay.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np

from g1d.ee_controller import vector
from g1d.native_temporal import smoothstep


@dataclass(frozen=True)
class JointTemporalConfig:
    source_hz: float = 30.0
    history_size: int = 4
    age_decay_s: float = 0.50
    arrival_ramp_s: float = 0.20
    expiration_ramp_s: float = 0.20

    def __post_init__(self) -> None:
        if self.history_size != 4 or any(
            not np.isfinite(x) or x <= 0
            for x in (self.source_hz, self.age_decay_s, self.arrival_ramp_s, self.expiration_ramp_s)
        ):
            raise ValueError('invalid joint temporal configuration')

    def to_dict(self) -> dict:
        return asdict(self)


def smooth_arm14_chunk(arm14: np.ndarray, *, passes: int = 2) -> np.ndarray:
    """Zero-phase endpoint-preserving [0.25, 0.5, 0.25] binomial smoother on [30, 14].

    Removes high-frequency diffusion step roughness without introducing phase lag
    or disturbing t=0 / t=-1 boundary continuity.
    """
    arr = np.asarray(arm14, dtype=np.float64).copy()
    if arr.ndim != 2 or arr.shape[0] < 3 or passes <= 0:
        return arr
    for _ in range(int(passes)):
        nxt = arr.copy()
        nxt[1:-1] = 0.25 * arr[:-2] + 0.50 * arr[1:-1] + 0.25 * arr[2:]
        arr = nxt
    return arr


def prepare_joint_chunk(packet: dict, received_at: float) -> dict:
    """Validate and timestamp an incoming direct-joint chunk packet."""
    arm14 = vector(packet['arm14'], (30, 14), 'arm14 chunk').astype(np.float64, copy=True)
    hands = np.clip(vector(packet['hands'], (30, 12), 'hands chunk'), 0.0, 1.0).astype(np.float64, copy=True)
    return dict(packet, arm14=arm14, hands=hands, received_at=float(received_at))


def interpolated_arm14(chunk: dict, now: float, hz: float) -> np.ndarray:
    """Linearly interpolate a 30 Hz joint trajectory at timestamp `now`."""
    arr = chunk['arm14']
    index = float(np.clip((now - chunk['observed_at']) * hz, 0.0, len(arr) - 1.0))
    lo = min(int(index), len(arr) - 2)
    frac = index - lo
    return arr[lo] * (1.0 - frac) + arr[lo + 1] * frac


def joint_reference(history: tuple[dict, ...], now: float, config: JointTemporalConfig) -> dict:
    """Blend active overlapping arm14 chunks at timestamp `now`."""
    if not history or not np.isfinite(now):
        raise ValueError('missing temporal history/time')
    active_hist = tuple(chunk for chunk in history if chunk['received_at'] <= now)
    if not active_hist:
        raise ValueError('no chunk has arrived at the requested time')

    latest = active_hist[-1]
    index = min(29, int(max(0.0, (now - latest['observed_at']) * config.source_hz)))
    raw_arm14 = latest['arm14'][index].copy()

    candidates: list[np.ndarray] = []
    weights: list[float] = []
    ids: list[int] = []
    for chunk in active_hist[-config.history_size:]:
        end = chunk['observed_at'] + (len(chunk['arm14']) - 1) / config.source_hz
        if now < chunk['observed_at'] or now > end or now < chunk['received_at']:
            continue
        arrival = smoothstep((now - chunk['received_at']) / config.arrival_ramp_s)
        expiration = smoothstep((end - now) / config.expiration_ramp_s)
        weight = float(np.exp(-(now - chunk['observed_at']) / config.age_decay_s) * arrival * expiration)
        if weight > 1e-12:
            candidates.append(interpolated_arm14(chunk, now, config.source_hz))
            weights.append(weight)
            ids.append(int(chunk['request_id']))

    if not weights:
        candidates = [interpolated_arm14(latest, now, config.source_hz)]
        weights = [1.0]
        ids = [int(latest['request_id'])]

    w = np.asarray(weights, dtype=np.float64)
    w /= w.sum()
    stacked = np.asarray(candidates, dtype=np.float64)
    fused_arm14 = np.einsum('n,nj->j', w, stacked)

    id_log = np.full(config.history_size, -1, dtype=np.int64)
    weight_log = np.zeros(config.history_size, dtype=np.float64)
    id_log[:len(ids)] = ids
    weight_log[:len(weights)] = w

    return dict(
        raw_arm14=raw_arm14,
        arm14=fused_arm14,
        hands=latest['hands'][index].copy(),
        request_id=int(latest['request_id']),
        index=int(index),
        ids=id_log,
        weights=weight_log,
        observed_at=float(latest['observed_at']),
        held_tail=bool(now > latest['observed_at'] + 29.0 / config.source_hz),
    )
