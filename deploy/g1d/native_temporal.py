"""Optional absolute-pose temporal ensemble before the unchanged native XR IK.

All candidate chunks already live in torso_link and have their own observation
timestamps. Hands use the latest chunk. No model, DDS or motor-loop code here.
"""
from dataclasses import asdict, dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from g1d.ee_controller import vector


@dataclass(frozen=True)
class TemporalConfig:
    source_hz: float = 30.
    history_size: int = 4
    age_decay_s: float = .35
    arrival_ramp_s: float = .067
    expiration_ramp_s: float = .10
    tracking_gain_s: float = 20.

    def __post_init__(self):
        if self.history_size != 4 or any(not np.isfinite(x) or x <= 0 for x in (
                self.source_hz, self.age_decay_s, self.arrival_ramp_s,
                self.expiration_ramp_s, self.tracking_gain_s)):
            raise ValueError('invalid temporal configuration')

    def to_dict(self):
        return asdict(self)


def smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def prepare_chunk(packet, received_at):
    """Precompute rotation interpolation outside the control/IK loops."""
    p = dict(packet, received_at=float(received_at))
    r = p['poses'][:, :, :3, :3]
    relative = np.swapaxes(r[:-1], -1, -2) @ r[1:]
    p['rotation_steps'] = Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(-1,2,3)
    return p


def interpolated_pose(chunk, now, hz):
    index = np.clip((now-chunk['observed_at'])*hz, 0., len(chunk['poses'])-1.)
    lo = min(int(index), len(chunk['poses'])-2)
    fraction = index-lo
    a, b = chunk['poses'][lo:lo+2]
    pose = np.broadcast_to(np.eye(4),(2,4,4)).copy()
    pose[:, :3, 3] = a[:, :3, 3]*(1-fraction)+b[:, :3, 3]*fraction
    pose[:, :3, :3] = a[:, :3, :3] @ Rotation.from_rotvec(chunk['rotation_steps'][lo]*fraction).as_matrix()
    return pose


def reference(history, now, config):
    if not history or not np.isfinite(now):
        raise ValueError('missing temporal history/time')
    history=tuple(chunk for chunk in history if chunk['received_at']<=now)
    if not history:raise ValueError('no chunk has arrived at the requested time')
    latest = history[-1]
    index = min(29, int(max(0.,(now-latest['observed_at'])*config.source_hz)))
    raw = latest['poses'][index]
    candidates, weights, ids = [], [], []
    for chunk in history[-config.history_size:]:
        end = chunk['observed_at']+(len(chunk['poses'])-1)/config.source_hz
        if now < chunk['observed_at'] or now > end or now < chunk['received_at']:
            continue
        arrival = smoothstep((now-chunk['received_at'])/config.arrival_ramp_s)
        expiration = smoothstep((end-now)/config.expiration_ramp_s)
        weight = np.exp(-(now-chunk['observed_at'])/config.age_decay_s)*arrival*expiration
        if weight > 1e-12:
            candidates.append(interpolated_pose(chunk,now,config.source_hz))
            weights.append(weight); ids.append(chunk['request_id'])
    if not weights:
        # First response has no predecessor; exhausted H30 uses the same hold
        # convention as the legacy chain until its actual model watchdog fires.
        candidates=[interpolated_pose(latest,now,config.source_hz)]
        weights=[1.];ids=[latest['request_id']]
    weights=np.asarray(weights);weights/=weights.sum();poses=np.asarray(candidates)
    fused=np.broadcast_to(np.eye(4),(2,4,4)).copy()
    fused[:,:3,3]=np.einsum('n,nsd->sd',weights,poses[:,:,:3,3])
    for side in range(2):
        fused[side,:3,:3]=Rotation.from_matrix(poses[:,side,:3,:3]).mean(weights=weights).as_matrix()
    id_log=np.full(config.history_size,-1,dtype=np.int64);weight_log=np.zeros(config.history_size)
    id_log[:len(ids)]=ids;weight_log[:len(weights)]=weights
    return dict(raw=raw.copy(),poses=fused,hands=latest['hands'][index].copy(),
                request_id=latest['request_id'],index=index,ids=id_log,weights=weight_log,
                observed_at=latest['observed_at'],held_tail=now>latest['observed_at']+29/config.source_hz)


class DampedHardwareEnvelope:
    """Same position/0.8rad/s/8rad/s² bounds, with target-distance braking.

    This replaces only the PC boundary limiter; native motor scheduling,
    measured-q clipping, gains, dq commands and feed-forward remain untouched.
    A suddenly moving target can outrun the braking distance; acceleration
    bounds take precedence over forcibly snapping the command to that target.
    """
    def __init__(self, initial, kin, gain=20., max_velocity=0.8):
        self.q=vector(initial,(14,),'initial command').copy()
        self.v=np.zeros(14);self.kin=kin;self.gain=float(gain);self.max_velocity=float(max_velocity)
        if not np.isfinite(self.gain) or self.gain<=0:raise ValueError('invalid damping gain')
        if not np.isfinite(self.max_velocity) or self.max_velocity<=0:raise ValueError('invalid max velocity')

    def step(self,target,dt):
        target=vector(target,(14,),'native command')
        if not np.isfinite(dt) or not 0<dt<=.05:raise RuntimeError('control cycle timeout')
        h=min(dt,.008);accel=8.;vmax=self.max_velocity
        e=np.clip(target,self.kin.lower,self.kin.upper)-self.q
        brake=np.sqrt((accel*h)**2+2*accel*np.abs(e))-accel*h
        desired=np.sign(e)*np.minimum.reduce((np.full(14,vmax),self.gain*np.abs(e),brake))
        down=np.sqrt((accel*h)**2+2*accel*np.maximum(self.q-self.kin.lower,0))-accel*h
        up=np.sqrt((accel*h)**2+2*accel*np.maximum(self.kin.upper-self.q,0))-accel*h
        low=np.maximum.reduce((np.full(14,-vmax),self.v-accel*h,-down))
        high=np.minimum.reduce((np.full(14,vmax),self.v+accel*h,up))
        if np.any(low>high+1e-9):raise RuntimeError('hardware envelope infeasible')
        self.v=np.clip(desired,low,high)
        self.q=np.clip(self.q+self.v*h,self.kin.lower,self.kin.upper)
        return self.q.copy()
