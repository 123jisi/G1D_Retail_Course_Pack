"""Differentiable Cartesian supervision for a calibrated arm chain."""

import torch
from torch import Tensor

from .configuration_pi05 import PI05ActionFKConfig


def arm_tip_position(joints: Tensor, config: PI05ActionFKConfig) -> Tensor:
    """Apply revolute rotations about the calibrated home axes in reverse order."""
    axes = joints.new_tensor(config.axes)
    pivots = joints.new_tensor(config.pivots)
    point = joints.new_tensor(config.tip).expand(*joints.shape[:-1], 3)
    for index in reversed(range(len(config.axes))):
        axis = axes[index].expand_as(point)
        offset = point - pivots[index]
        angle = joints[..., index:index + 1]
        cosine = angle.cos()
        point = (
            pivots[index] + cosine * offset + angle.sin() * torch.linalg.cross(axis, offset)
            + (1.0 - cosine) * axis * (axis * offset).sum(dim=-1, keepdim=True)
        )
    return point


def action_fk_loss(
    prediction: Tensor,
    target: Tensor,
    state: Tensor,
    is_pad: Tensor | None,
    config: PI05ActionFKConfig,
) -> Tensor:
    """Return per-sample squared position error in m² over valid early actions."""
    joints = len(config.axes)
    steps = config.steps
    if min(prediction.shape[-1], target.shape[-1], state.shape[-1]) < joints:
        raise ValueError("The batch does not contain all FK joints")

    target = target[:, :steps, :joints].float()
    prediction = prediction[:, :steps, :joints].float()
    action_low = target.new_tensor(config.action_q01)
    action_span = target.new_tensor(config.action_q99) - action_low
    state_low = target.new_tensor(config.state_q01)
    state_span = target.new_tensor(config.state_q99) - state_low
    anchor = (state[:, None, :joints].float() + 1) * state_span / 2 + state_low
    target_joints = anchor + (target + 1) * action_span / 2 + action_low
    predicted_joints = anchor + (prediction + 1) * action_span / 2 + action_low
    errors = (arm_tip_position(predicted_joints, config) - arm_tip_position(target_joints, config))
    squared_distance = errors.square().sum(dim=-1)
    if is_pad is None:
        return squared_distance.mean(dim=1)
    valid = ~is_pad[:, :steps].bool()
    return squared_distance.masked_fill(~valid, 0.0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
