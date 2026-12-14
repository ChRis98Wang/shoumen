"""Device tensor records exchanged by the solver, skill terms and replay diagnostics."""

from typing import NamedTuple

import torch


class T1GPUFeedback(NamedTuple):
    q: torch.Tensor
    rpy: torch.Tensor
    toe_positions: torch.Tensor
    base_pose: torch.Tensor
    base_velocity: torch.Tensor


class T1GPUStep(NamedTuple):
    feedback: T1GPUFeedback
    torque: torch.Tensor
    loaded: torch.Tensor
    collision: torch.Tensor
    airborne: torch.Tensor
