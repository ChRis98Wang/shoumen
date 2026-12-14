"""Play one T1 skill per world in a native Newton scene."""

from contextlib import contextmanager

import gymnasium as gym
import torch

from isaaclab.managers import TerminationTermCfg
from isaaclab.utils.configclass import configclass

from shoumen.evaluate_skills import SKILL_IDS
from shoumen.learning.imitation import LEGACY
from shoumen.learning.reward_profiles import PAPER_V1

from . import NEWTON_PLAY_TASK_ID
from .goalkeeper_env import GoalkeeperManagerEnv
from .goalkeeper_env_cfg import GoalkeeperNewtonBatchEnvCfg, GoalkeeperNewtonSceneCfg, TerminationsCfg
from .mdp.terminations import playback_timeout


@configclass
class PlayTerminationsCfg(TerminationsCfg):
    time_out = TerminationTermCfg(func=playback_timeout, time_out=True)


@configclass
class GoalkeeperNewtonPlayEnvCfg(GoalkeeperNewtonBatchEnvCfg):
    scene: GoalkeeperNewtonSceneCfg = GoalkeeperNewtonBatchEnvCfg().scene.replace(num_envs=len(SKILL_IDS))
    side: str = "alternate"
    full_episode: bool = False
    terminations: PlayTerminationsCfg = PlayTerminationsCfg()


class GoalkeeperNewtonPlayEnv(GoalkeeperManagerEnv):
    default_cfg_type = GoalkeeperNewtonPlayEnvCfg
    cfg: GoalkeeperNewtonPlayEnvCfg

    def _configure_backend(self, cfg: GoalkeeperNewtonPlayEnvCfg) -> None:
        if cfg.scene.num_envs != len(cfg.skills) or (
            cfg.skills != SKILL_IDS and (len(cfg.skills) != 1 or cfg.skills[0] not in SKILL_IDS)
        ):
            raise ValueError("Choose one skill or sidestep, dive and jump in that order, with one world per skill")
        if torch.device(cfg.sim.device).type != "cuda":
            raise ValueError("Native Newton skill playback requires a CUDA device")
        if cfg.side not in ("left", "right", "alternate"):
            raise ValueError("Playback side must be left, right, or alternate")
        super()._configure_backend(cfg)

    def _initialize_runtime(self):
        super()._initialize_runtime()
        self.episode_counts = torch.zeros_like(self.episode_length_buf)

    @property
    def episode_sides(self) -> torch.Tensor:
        """Current command direction by row after reset, with +1 left and -1 right."""
        return self.core._side

    def _episode_reset_side(self, env_ids):
        if self._full_reset:
            self.episode_counts.fill_(1)
        else:
            self.episode_counts[env_ids] += 1
        if self.cfg.side == "alternate":
            return 2 * self.episode_counts.remainder(2) - 1
        return 1 if self.cfg.side == "left" else -1

    def augment_info(self, info):
        info["episode"] = self.episode_counts.clone()


@contextmanager
def open_skill_play_task(*, skills, seed, randomize, urdf, device, side, imitation_mode=LEGACY, reward_profile=PAPER_V1,
                         full_episode=False):
    """Open the playback task in the caller's active Isaac Lab application."""
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(NEWTON_PLAY_TASK_ID, device=str(device), num_envs=len(skills), use_fabric=False)
    cfg.skills = skills
    cfg.seed, cfg.randomize, cfg.urdf, cfg.side = seed, randomize, urdf, side
    cfg.full_episode = full_episode
    cfg.imitation_mode = imitation_mode
    cfg.reward_profile = reward_profile
    cfg.sample_gap_commands = False
    task = gym.make(NEWTON_PLAY_TASK_ID, cfg=cfg)
    try:
        yield task.unwrapped
    finally:
        task.close()
