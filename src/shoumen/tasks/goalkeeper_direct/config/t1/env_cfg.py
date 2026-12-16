"""Configurations for the single-world CPU XPBD goalkeeper task."""

from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import numpy as np

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

from shoumen.learning.imitation import LEGACY
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP
from shoumen.assets.asset import DEFAULT_URDF
from shoumen.sim.low_level import simulation_cfg
from shoumen.timing import CONTROL_HZ, EPISODE_STEPS, PHYSICS_STEPS_PER_CONTROL


@configclass
class GoalkeeperEnvCfg(DirectRLEnvCfg):
    """Shared configuration for the normalized 12-action, 436-observation controller."""

    sim: SimulationCfg = simulation_cfg()
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=0.0, replicate_physics=False)
    seed: int | None = 0
    decimation: int = PHYSICS_STEPS_PER_CONTROL
    episode_length_s: float = EPISODE_STEPS / CONTROL_HZ
    observation_space = 436
    action_space = gym.spaces.Box(-1.0, 1.0, (12,), dtype=np.float32)
    state_space = 0
    ui_window_class_type = None
    compute_final_obs: bool = True

    skill: int = SIDESTEP
    urdf: str | Path = DEFAULT_URDF
    randomize: bool = True
    imitation_mode: str = LEGACY
    auto_reset: bool = True
    scene_setup: Callable | None = None

    def __post_init__(self):
        self.sim.render_interval = self.decimation


@configclass
class SidestepEnvCfg(GoalkeeperEnvCfg):
    skill: int = SIDESTEP


@configclass
class DiveEnvCfg(GoalkeeperEnvCfg):
    skill: int = DIVE


@configclass
class JumpEnvCfg(GoalkeeperEnvCfg):
    skill: int = JUMP


@configclass
class GoalkeeperBatchEnvCfg(GoalkeeperEnvCfg):
    """Mixed-skill lanes in independent native Newton worlds on one CUDA device."""

    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=8192, env_spacing=0.0, replicate_physics=True)
    skills: tuple[int, ...] = (SIDESTEP, DIVE, JUMP)

    def __post_init__(self):
        super().__post_init__()
        self.sim.device = "cuda:0"
