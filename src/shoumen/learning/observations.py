"""Tensor layouts for the planner and low-level skill policies."""

import torch
from torch import Tensor


def planner_observation(
    ball_g: Tensor,
    valid: Tensor,
    q: Tensor,
    rpy: Tensor,
    previous_targets: Tensor,
    last_skill: Tensor,
    last_bezier: Tensor,
    phase: Tensor,
) -> Tensor:
    """Pack oldest-first six-frame histories and a one-hot last skill into 203 inputs."""
    batch = q.shape[0]
    mask = valid.bool().reshape(batch, 6, 1)
    frames = torch.cat((torch.where(mask, ball_g, 0), mask.to(q.dtype), q, rpy, previous_targets), dim=-1)
    return torch.cat((frames.reshape(batch, 186), last_skill.reshape(batch, 4),
                      last_bezier.reshape(batch, 12), phase.reshape(batch, 1)), dim=-1)


def skill_observation(bezier: Tensor, phase: Tensor, q: Tensor, rpy: Tensor, previous_targets: Tensor) -> Tensor:
    """Pack 16 sensor frames and 15 past actions for the 436-input skill controller."""
    batch = q.shape[0]
    sensors = torch.cat((q, rpy), dim=-1)
    return torch.cat((bezier.reshape(batch, 15), phase.reshape(batch, 1),
                      sensors.reshape(batch, 240), previous_targets.reshape(batch, 180)), dim=-1)
