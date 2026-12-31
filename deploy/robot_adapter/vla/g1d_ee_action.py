"""Independent EE24 contract: absolute xyz/rotvec or replan-relative SE(3).

This module has no model, DDS or robot publisher dependencies. Source recordings
remain raw77/raw44 with xyz Euler angles. Learned actions never contain joints.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from vla.g1d_elbow_posture import G1DElbowPostureProjector

EE_DIM = 24
POSE_KEYS = ('left_arm_pose.qpos', 'right_arm_pose.qpos')
HAND_KEYS = ('left_ee.qpos', 'right_ee.qpos')
KEYS = POSE_KEYS + HAND_KEYS


class EEIKRejection(ValueError):
    """Rejected proposal diagnostics for logging; never an executable action."""
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(f"Invalid EE IK at chunk frames {diagnostics['invalid_frames']}; execution rejected")


def validate(value, dim, label):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim < 1 or a.shape[-1] != dim or not np.isfinite(a).all():
        raise ValueError(f'{label} must be finite with final dimension {dim}: {a.shape}')
    return a


def compact_recorded(raw, dimension):
    """Source Euler poses plus hands -> explicit absolute EE24 rotvec poses."""
    a = validate(raw, dimension, 'recorded state/action')
    if dimension not in (77, 44):
        raise ValueError('only source raw77 state and raw44 action are supported')
    out = np.concatenate((a[..., 14:26], a[..., 26:38]), axis=-1).copy()
    for start in (0, 6):
        angles = out[..., start+3:start+6]
        out[..., start+3:start+6] = Rotation.from_euler('xyz', angles.reshape(-1, 3)).as_rotvec().reshape(angles.shape)
    return out.astype(np.float32)


def relative_actions(absolute24, anchor24):
    """T_rel = inverse(T_anchor) @ T_target; one anchor for the whole chunk."""
    a = validate(absolute24, EE_DIM, 'absolute actions')
    anchor = validate(anchor24, EE_DIM, 'absolute anchor')
    if a.ndim != 2 or anchor.shape != (EE_DIM,):
        raise ValueError('expected [H,24] actions and [24] anchor')
    out = a.copy()
    for start in (0, 6):
        rot = Rotation.from_rotvec(anchor[start+3:start+6])
        out[:, start:start+3] = rot.inv().apply(a[:, start:start+3] - anchor[start:start+3])
        out[:, start+3:start+6] = (rot.inv() * Rotation.from_rotvec(a[:, start+3:start+6])).as_rotvec()
    return out.astype(np.float32)


def absolute_actions(relative24, anchor24):
    a = validate(relative24, EE_DIM, 'relative actions')
    anchor = validate(anchor24, EE_DIM, 'absolute anchor')
    if a.ndim != 2 or anchor.shape != (EE_DIM,):
        raise ValueError('expected [H,24] actions and [24] anchor')
    out = a.copy()
    for start in (0, 6):
        rot = Rotation.from_rotvec(anchor[start+3:start+6])
        out[:, start:start+3] = rot.apply(a[:, start:start+3]) + anchor[start:start+3]
        out[:, start+3:start+6] = (rot * Rotation.from_rotvec(a[:, start+3:start+6])).as_rotvec()
    return out.astype(np.float32)


def join_modalities(values):
    return np.concatenate([np.asarray(values[key]) for key in KEYS], axis=-1)


class G1DEndEffectorDecoder(G1DElbowPostureProjector):
    """Use the existing elbow weights and exact collection FK for EE targets.

    Returns proposals and explicit per-frame validity. There is no joint-model
    prediction to fall back to. An execution caller must reject invalid chunks;
    offline analysis may retain proposals and score them with validity reported.
    """
    def decode_absolute(self, absolute24, measured_arm14, *, require_valid=True):
        actions = validate(absolute24, EE_DIM, 'absolute EE actions')
        measured = validate(measured_arm14, 14, 'measured arms')
        if actions.ndim != 2 or not len(actions) or measured.shape != (14,):
            raise ValueError('expected nonempty [H,24] targets and [14] measured arms')
        cfg = self.config
        prediction = np.zeros((len(actions), 44), dtype=np.float32)
        residuals = np.zeros((len(actions), 2, 2), dtype=np.float64)
        target_matrices = np.tile(np.eye(4), (len(actions), 2, 1, 1))
        for side_i, side in enumerate(('left', 'right')):
            sl = slice(side_i * 7, (side_i + 1) * 7)
            low, high = self.bounds[side]
            seed = np.clip(measured[sl], low + 1e-6, high - 1e-6)
            weights = np.full(7, cfg.other_regularization)
            weights[3] = cfg.elbow_regularization
            poses = actions[:, side_i*6:(side_i+1)*6]
            for frame, pose in enumerate(poses):
                target = target_matrices[frame, side_i]
                target[:3, 3] = pose[:3]
                target[:3, :3] = Rotation.from_rotvec(pose[3:]).as_matrix()
                def error(q):
                    actual = self.transform(side, q)
                    return np.r_[actual[:3, 3] - target[:3, 3],
                        cfg.rotation_cost_scale * Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).as_rotvec(),
                        weights * (q - seed)]
                result = least_squares(error, seed, bounds=(low, high), max_nfev=cfg.max_nfev,
                                       ftol=1e-6, xtol=1e-6, gtol=1e-6)
                actual = self.transform(side, result.x)
                residuals[frame, side_i] = (np.linalg.norm(actual[:3, 3] - pose[:3]),
                    Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).magnitude())
                prediction[frame, sl] = result.x
                seed = result.x
        hands = actions[:, 12:24]
        prediction[:, 26:38] = np.clip(hands, 0, 1)
        valid = (residuals[:, :, 0].max(1) <= cfg.position_tolerance_m) & (
                 residuals[:, :, 1].max(1) <= cfg.rotation_tolerance_rad)
        diag = dict(ik_valid=valid, ik_residuals=residuals, absolute_targets=target_matrices,
                    hand_clip_count=int(np.sum((hands < 0) | (hands > 1))))
        if require_valid and not valid.all():
            raise EEIKRejection(dict(invalid_frames=np.flatnonzero(~valid).tolist(),
                ik_valid=valid.copy(), ik_residuals=residuals.copy(),
                position_tolerance_m=cfg.position_tolerance_m,
                rotation_tolerance_rad=cfg.rotation_tolerance_rad,
                absolute_targets=target_matrices.copy(), measured_arm14=measured.copy(),
                rejected_arm14=prediction[:, :14].copy()))
        return prediction, diag
