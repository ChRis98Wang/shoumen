"""Convert integrated control-window scores into rates for Isaac Lab."""

import torch
from isaaclab.managers import ManagerTermBase

from shoumen.learning.bezier_reward import BezierReward
from shoumen.learning.grip_v2 import GripRewardV2, score_window
from shoumen.learning.reward_profiles import GRIP_V2, PAPER_V1, reward_profile_from


def paper_reward(env):
    """Base score used when a rollout adapter must validate a transition first."""
    reward, _, _ = env.action_manager.get_term("legs").finish()
    return reward / env.step_dt


class SkillReward(ManagerTermBase):
    """Give Gym users the configured profile, including whole-episode credit."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        profile = reward_profile_from({"reward_profile": env.cfg.reward_profile})
        self.scorer = None
        if profile != PAPER_V1:
            scorer = GripRewardV2 if profile == GRIP_V2 else BezierReward
            self.scorer = scorer(env.num_envs, env.device)

    def reset(self, env_ids=None):
        if self.scorer is None:
            return
        if env_ids is None:
            self.scorer.reset()
        else:
            mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            mask[env_ids] = True
            self.scorer.reset(mask)

    def __call__(self, env):
        if self.scorer is None:
            return paper_reward(env)
        _, failed, timeout = env.action_manager.get_term("legs").finish()
        reward, terms = score_window(
            self.scorer, env.extras, env.core.skill_ids, failed, timeout, env.extras["simulation_invalid"]
        )
        env.extras.update(terms)
        return reward / env.step_dt
