"""Prepare from a physically standing T1, then run one learned skill."""

import torch

from shoumen.learning.grip_v2 import GRIP, posture_terms
from shoumen.sim.grip_task import T1GripGPUEnv
from shoumen.sim.low_level import ACTIVE_STEPS


class PreparedGripEnv(T1GripGPUEnv):
    """Execute the same final K preparation controls in low training and Planner."""

    @torch.no_grad()
    def begin_control(self, actions):
        idle = self._frame < self._start - GRIP.preparation_steps
        return super().begin_control(actions.masked_fill(idle[:, None], 0.0))

    @torch.no_grad()
    def finish_control(self, control, window):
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
            ),
        )
        return reward, terminated, truncated, info
