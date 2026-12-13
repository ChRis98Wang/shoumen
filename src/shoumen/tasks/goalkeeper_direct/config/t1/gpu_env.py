"""Isaac Lab task configuration and Gym interface for the CUDA batch runner."""
from contextlib import contextmanager

import gymnasium as gym
import numpy as np
from gymnasium.vector.utils import batch_space
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.learning.imitation import LEGACY
from shoumen.sim.gpu_task import T1GPUEnv
from shoumen.sim.low_level import EPISODE_STEPS
from . import GPU_TASK_ID
from .env_cfg import GoalkeeperBatchEnvCfg


class GoalkeeperBatchEnv(gym.Env):
    """Expose the device-resident policy group and terminal observations through Gym."""

    metadata = {"render_modes": []}

    def __init__(self, cfg=None, render_mode=None, *, env_cfg_entry_point=None, shoumen_ppo_cfg_entry_point=None,
                 rsl_rl_cfg_entry_point=None):
        self.cfg = cfg if cfg is not None else GoalkeeperBatchEnvCfg()
        if render_mode is not None:
            raise ValueError("Use scripts/play.py to display a checkpoint in Isaac Sim")
        if not str(self.cfg.sim.device).startswith("cuda"):
            raise ValueError("The batched T1 task requires a CUDA device")
        self.num_envs = self.cfg.scene.num_envs
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(12,), dtype=np.float32)
        self.single_observation_space = gym.spaces.Dict(
            {"policy": gym.spaces.Box(-np.inf, np.inf, shape=(436,), dtype=np.float32)}
        )
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.core = T1GPUEnv(self.num_envs, self.cfg.skills, self.cfg.seed, self.cfg.randomize,
                             self.cfg.urdf, device=self.cfg.sim.device, imitation_mode=self.cfg.imitation_mode)
        self.device = self.core.device

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return {"policy": self.core.reset(seed=seed, side=(options or {}).get("side"))}, {}

    def step(self, actions):
        observation, reward, terminated, truncated, info = self.core.step(actions)
        return {"policy": observation}, reward, terminated, truncated, info

    def close(self):
        if self.core is not None:
            self.core.close()
            self.core = None


def _make_task(num_envs, skills, seed, randomize, urdf, device, imitation_mode):
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(GPU_TASK_ID, device=str(device), num_envs=num_envs)
    cfg.skills = (skills,) if isinstance(skills, int) else tuple(skills)
    cfg.seed, cfg.randomize, cfg.urdf = seed, randomize, urdf
    cfg.imitation_mode = imitation_mode
    return gym.make(GPU_TASK_ID, cfg=cfg)


@contextmanager
def open_gpu_task(num_envs, skills=(1, 2, 3), seed=0, randomize=True, urdf=DEFAULT_URDF, *,
                  device="cuda:0", imitation_mode=LEGACY):
    """Open the registered Newton task for the original training and parity checks."""
    task = _make_task(num_envs, skills, seed, randomize, urdf, device, imitation_mode)
    try:
        yield task.unwrapped.core
    finally:
        task.close()


class T1RslVecEnv(VecEnv):
    """RSL-RL's vector interface on the registered native Newton task."""

    def __init__(self, task):
        self.task = task
        self.core = task.unwrapped.core
        self.cfg = task.unwrapped.cfg
        self.device = self.core.device
        self.num_envs = self.core.num_envs
        self.num_actions = self.core.action_dim
        self.max_episode_length = EPISODE_STEPS
        self._observations = None

    @property
    def episode_length_buf(self):
        return self.core._frame

    def reset(self, *, seed=None):
        observations, extras = self.task.reset(seed=seed)
        self._observations = TensorDict(observations, batch_size=[self.num_envs])
        return self._observations, extras

    def get_observations(self):
        if self._observations is None:
            self.reset()
        return self._observations

    def step_with_terminations(self, actions):
        obs, rewards, terminated, truncated, extras = self.task.step(actions)
        self._observations = TensorDict(obs, batch_size=[self.num_envs])
        return self._observations, rewards, terminated, truncated, extras

    def step(self, actions):
        obs, rewards, terminated, truncated, extras = self.step_with_terminations(actions)
        return obs, rewards, (terminated | truncated).long(), {**extras, "time_outs": truncated}

    def close(self):
        self.task.close()


@contextmanager
def open_rsl_task(num_envs, skills=(1, 2, 3), seed=0, randomize=True, urdf=DEFAULT_URDF, *,
                  device="cuda:0", imitation_mode=LEGACY):
    task = _make_task(num_envs, skills, seed, randomize, urdf, device, imitation_mode)
    try:
        yield T1RslVecEnv(task)
    finally:
        task.close()
