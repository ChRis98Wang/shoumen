"""Midpoint and gap controller for native T1 simulation."""

import torch

from shoumen.learning.front_pair import (
    GAP_DEFAULT_M, GAP_MAX_M, GAP_MIN_M, GAP_OBS_DIM, append_gap_observation, decode_midpoint_curves,
    front_pair_geometry, front_pair_reward, midpoint_curve_tables,
)
from shoumen.learning.motion import SIDESTEP
from shoumen.sim.gpu_task import ACTIVE, T1GPUEnv
from shoumen.timing import ACTIVE_STEPS


class T1GripGPUEnv(T1GPUEnv):
    """Use the original history and physical control with independent midpoint and gap targets."""

    obs_dim = GAP_OBS_DIM

    def __init__(self, *args, seed=0, sample_gap_commands=True, **kwargs):
        super().__init__(*args, seed=seed, **kwargs)
        self._gap_rng = torch.Generator(device=self.device).manual_seed(seed ^ 0x3C6EF372)
        self._sample_gap_commands = sample_gap_commands
        self._midpoint_tables = midpoint_curve_tables(self._initial_feet, self.imitation_mode)
        self._initial_gap = front_pair_geometry(self._initial_feet).actual_m

    def _decode_curves(self, coefficients):
        return decode_midpoint_curves(self.skill_ids, coefficients, self._initial_feet, tables=self._midpoint_tables)

    def _tracking_feedback(self, toe_positions):
        # The existing sidestep controller reads one selected feedback point.
        # Supply the midpoint to that tracker while retaining the real pair
        # independently for the grip observation, metrics, and geometry reward.
        return torch.where((self.skill_ids == SIDESTEP)[:, None, None],
                           toe_positions.mean(dim=1, keepdim=True), toe_positions)

    def reset_buffers(self, *, seed=None, side=None):
        if seed is not None:
            self._gap_rng.manual_seed(seed ^ 0x3C6EF372)
        self._gap_command = torch.full_like(self._initial_gap, GAP_DEFAULT_M)
        self._actual_feet = self._initial_feet
        return super().reset_buffers(seed=seed, side=side)

    def _reset_episodes(self, mask, side=None):
        super()._reset_episodes(mask, side)
        if self._sample_gap_commands:
            u = torch.rand(self.num_envs, device=self.device, generator=self._gap_rng)
            self._gap_command = torch.where(mask, GAP_MIN_M + u * (GAP_MAX_M - GAP_MIN_M), self._gap_command)
        self._actual_feet = torch.where(mask[:, None, None], self._initial_feet, self._actual_feet)
        self._feet = self._tracking_feedback(self._feet)

    def _observation(self):
        return append_gap_observation(super()._observation(), self._gap_command,
                                      front_pair_geometry(self._actual_feet).actual_m)

    def finish_control(self, control, window):
        phase = (self._frame - self._start + 1).clamp(0, ACTIVE_STEPS) / ACTIVE_STEPS
        measured = window.feedback
        self._actual_feet = self._local(measured.toe_positions)
        tracking = window._replace(feedback=measured._replace(
            toe_positions=self._tracking_feedback(measured.toe_positions),
        ))
        reward, terminated, truncated, info = super().finish_control(control, tracking)
        pair = front_pair_reward(
            skill_ids=self.skill_ids, phase=phase, command_gap_m=self._gap_command,
            initial_gap_m=self._initial_gap, toe_xyz_m=self._actual_feet,
            heading_rad=measured.rpy[:, 2] - self._initial.rpy[:, 2],
            tracking_error_m=info["tracking_error_m"], active=info["stage"] == ACTIVE, valid=~terminated,
            imitation_mode=self.imitation_mode,
        )
        info.update(toe_xyz_m=self._actual_feet, **pair.info(), pair_gap_total=pair.total)
        return reward, terminated, truncated, info
