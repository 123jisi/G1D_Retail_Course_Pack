"""Time-aligned ACT-style joint ensemble using WLA's temporal weight law.

This is joint-space fusion, not the WLA Cartesian rotation averaging or IK.
Hands always follow the newest arrived prediction.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JointTemporalConfig:
    source_hz: float = 30.0
    history_size: int = 4
    age_decay_s: float = 0.35
    arrival_ramp_s: float = 0.067
    expiration_ramp_s: float = 0.10


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def validate_packet(packet):
    actions = np.asarray(packet['actions'], dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 44 or len(actions) < 2:
        raise ValueError('joint TE requires finite [H>=2,44] predictions')
    if not np.all(np.isfinite(actions)) or not np.all(np.isfinite(
            [packet['observed_at'], packet['received_at']])):
        raise ValueError('non-finite joint TE packet')
    if packet['received_at'] < packet['observed_at']:
        raise ValueError('response precedes observation')
    return dict(packet, actions=actions.copy())


def reference(history, now, config=JointTemporalConfig()):
    if not np.isfinite(now):
        raise ValueError('non-finite reference time')
    arrived = [p for p in history if p['received_at'] <= now]
    if not arrived:
        raise ValueError('no arrived joint prediction')
    latest = arrived[-1]

    def interpolate(packet):
        index = np.clip((now - packet['observed_at']) * config.source_hz,
                        0.0, len(packet['actions']) - 1.0)
        lo = min(int(index), len(packet['actions']) - 2)
        return ((1.0 - (index - lo)) * packet['actions'][lo]
                + (index - lo) * packet['actions'][lo + 1])

    index = int(np.clip((now - latest['observed_at']) * config.source_hz,
                        0, len(latest['actions']) - 1))
    raw = latest['actions'][index].copy()
    candidates, weights, ids = [], [], []
    for packet in arrived[-config.history_size:]:
        end = packet['observed_at'] + (len(packet['actions']) - 1) / config.source_hz
        if now < packet['observed_at'] or now > end:
            continue
        weight = (np.exp(-(now - packet['observed_at']) / config.age_decay_s)
                  * smoothstep((now - packet['received_at']) / config.arrival_ramp_s)
                  * smoothstep((end - now) / config.expiration_ramp_s))
        if weight > 1e-12:
            candidates.append(interpolate(packet)[:14])
            weights.append(weight)
            ids.append(packet['request_id'])
    if not weights:
        candidates, weights, ids = [interpolate(latest)[:14]], [1.0], [latest['request_id']]
    weights = np.asarray(weights)
    weights /= weights.sum()
    fused = raw.copy()
    fused[:14] = np.einsum('n,nd->d', weights, candidates)
    id_log = np.full(config.history_size, -1, dtype=np.int64)
    weight_log = np.zeros(config.history_size)
    id_log[:len(ids)], weight_log[:len(weights)] = ids, weights
    end = latest['observed_at'] + (len(latest['actions']) - 1) / config.source_hz
    return dict(raw=raw, action=fused, ids=id_log, weights=weight_log,
                held_tail=now > end, request_id=latest['request_id'])
