"""Each episode samples one skill trajectory in the lane's local frame."""

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass


class SkillCommand(CommandTerm):
    @property
    def command(self):
        core = self._env.core
        if not core._ready:
            return torch.zeros(self.num_envs, 15, device=self.device)
        return core._points.flatten(start_dim=1)

    def _resample_command(self, env_ids):
        self._env.reset_commands(self._env.lane_ids(env_ids))

    def _update_command(self):
        # The planner can replace the five points during an episode.
        pass

    def _update_metrics(self):
        pass


@configclass
class SkillCommandCfg(CommandTermCfg):
    class_type: type = SkillCommand
    # A lane finishes in <= 10 s. Only a reset should sample a fresh command.
    resampling_time_range: tuple[float, float] = (20.0, 20.0)
