"""T1 command timing shared by native training, playback, Planner and evaluation."""

import torch

from shoumen.learning.grip_v2 import GRIP, posture_terms
from shoumen.learning.motion import STAND
from shoumen.low_level_replay import (
    RETURN_FLOOR, RETURN_HOLD_STEPS, RETURN_RAMP_STEPS, keeper_command, residual_scale,
)
from shoumen.sim.grip_task import T1GripGPUEnv
from shoumen.timing import ACTIVE_STEPS, CONTROL_HZ


class PreparedGripEnv(T1GripGPUEnv):
    """Expose only committed commands. The skill clock also encodes recovery."""

    def reset_buffers(self, **kwargs):
        self._previous_q = self._initial.q.clone()
        return super().reset_buffers(**kwargs)

    def _reset_episodes(self, mask, side=None):
        super()._reset_episodes(mask, side)
        # Unnoised joint deltas are reward-only. Never span two episodes.
        self._previous_q = torch.where(mask[:, None], self._initial.q, self._previous_q)

    def _actor_command(self, age):
        return keeper_command(self.skill_ids, age, self._points, self._gap_command)

    @torch.no_grad()
    def begin_control(self, actions):
        age = self._frame - self._start
        idle = (self.skill_ids == STAND) | (age < -GRIP.preparation_steps)
        # Do not alter the sampled actions retained by the PPO rollout.
        scaled = (actions * residual_scale(age)[:, None]).masked_fill(idle[:, None], 0.)
        return super().begin_control(scaled)

    @torch.no_grad()
    def finish_control(self, control, window):
        target_delta = control.target - self._targets[:, -1]
        reward, terminated, truncated, info = super().finish_control(control, window)
        age = self._frame - self._start
        reference = self._pose_table[
            self.skill_ids, (self._side < 0).long(), age.clamp(0, ACTIVE_STEPS)
        ]
        feedback = window.feedback
        info.update(
            grip_age=age,
            **posture_terms(
                skill=self.skill_ids,
                rpy_delta=feedback.rpy - self._initial.rpy,
                height_error=feedback.base_pose[:, 2] - self._initial_height,
                reference=reference[:, 12:],
                omega=feedback.base_velocity[:, 3:],
                joint_error=feedback.q - self._stance,
                loaded=window.loaded,
                joint_velocity=(feedback.q - self._previous_q) * CONTROL_HZ,
                target_delta=target_delta,
                up_z=feedback.rpy[:, 0].cos() * feedback.rpy[:, 1].cos(),
            ),
        )
        self._previous_q.copy_(feedback.q)
        info.update(self._deployment_signals(window))
        return reward, terminated, truncated, info
