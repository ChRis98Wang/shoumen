"""Policy observation in checkpoint feature order."""

import torch
from shoumen.learning.reward_profiles import policy_observation_dim


def skill_state(env):
    if not env.core._ready:
        width = policy_observation_dim({"reward_profile": env.cfg.reward_profile})
        return torch.zeros(env.num_envs, width, device=env.device)
    return env.core._observation()
