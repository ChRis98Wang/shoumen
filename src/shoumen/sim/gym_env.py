"""The single-world Gym interface used by the checkpoint-compatible PPO runner."""

from contextlib import ExitStack
from pathlib import Path

import gymnasium as gym
import torch

from shoumen.learning.motion import SKILL_NAMES
from shoumen.learning.imitation import LEGACY
from shoumen.learning.reward_profiles import GRIP_PROFILES, GRIP_V2, PAPER_V1
from shoumen.assets.asset import DEFAULT_URDF


def task_id(skill):
    return f"Shoumen-Goalkeeper-{SKILL_NAMES[skill].capitalize()}-T1-Direct"


def resolve_skill(task):
    import shoumen.tasks

    for skill in range(1, len(SKILL_NAMES)):
        if task_id(skill) == task:
            gym.spec(task)
            return skill
    raise ValueError(f"Unknown T1 skill task {task!r}")


def scalar_skill_env(skill, *, seed, randomize, urdf, imitation_mode=LEGACY,
                     reward_profile=PAPER_V1, sample_gap_commands=True):
    options = dict(seed=seed, randomize=randomize, urdf=urdf, imitation_mode=imitation_mode)
    if reward_profile in GRIP_PROFILES:
        from shoumen.sim.grip_cpu import GripSkillEnv

        return GripSkillEnv(skill, sample_gap_commands=sample_gap_commands, prepared=reward_profile == GRIP_V2, **options)
    return GymSkillEnv(skill, **options)


class GymSkillEnv:
    """Adapt the registered Isaac Lab task to the existing scalar PPO sampler."""

    def __init__(self, skill, seed=0, randomize=True, urdf=DEFAULT_URDF, *, imitation_mode=LEGACY):
        self.skill = skill
        self.seed = seed
        self.randomize = randomize
        self.urdf = Path(urdf)
        self.imitation_mode = imitation_mode

    def __enter__(self):
        import shoumen.tasks
        from isaaclab.app import launch_simulation

        from isaaclab_tasks.utils import parse_env_cfg

        name = task_id(self.skill)
        cfg = parse_env_cfg(name, device="cpu", num_envs=1)
        cfg.seed, cfg.urdf, cfg.randomize = self.seed, self.urdf, self.randomize
        cfg.imitation_mode = self.imitation_mode
        cfg.auto_reset = False
        with ExitStack() as setup:
            setup.enter_context(launch_simulation(cfg.sim, {"headless": True, "visualizer": []}))
            self.task = gym.make(name, cfg=cfg)
            setup.callback(self.task.close)
            self.core = self.task.unwrapped.core
            self.stack = setup.pop_all()
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    @property
    def episode_parameters(self):
        return self.core.episode_parameters

    @property
    def versions(self):
        return self.core.versions

    def reset(self, side=None, *, seed=None):
        obs, _ = self.task.reset(seed=seed, options={"side": side})
        return obs["policy"][0].detach().cpu().numpy().copy()

    def step(self, action):
        action = torch.as_tensor(action, dtype=torch.float32).reshape(1, 12)
        obs, reward, terminated, truncated, info = self.task.step(action)
        return (obs["policy"][0].detach().cpu().numpy().copy(), reward.item(),
                terminated.item(), truncated.item(), info)
