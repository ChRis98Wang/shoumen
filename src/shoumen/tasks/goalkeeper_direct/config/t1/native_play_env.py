"""Play one world of each T1 skill in a shared native Newton scene."""

from contextlib import contextmanager

import gymnasium as gym
import torch

from isaaclab.utils.configclass import configclass

from shoumen.learning.imitation import KEEPER_V1
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP
from shoumen.learning.reward_profiles import FIFTY_HZ
from shoumen.sim.grip_v2 import RETURN_HOLD_STEPS, RETURN_RAMP_STEPS
from shoumen.sim.low_level import ACTIVE_STEPS, CONTROL_HZ

from . import NEWTON_PLAY_TASK_ID
from .native_train_cfg import GoalkeeperNewtonBatchEnvCfg, GoalkeeperNewtonSceneCfg
from .native_train_env import GoalkeeperNewtonEnv


PLAY_SKILLS = (SIDESTEP, DIVE, JUMP)
RECOVERY_STEPS = RETURN_HOLD_STEPS + RETURN_RAMP_STEPS + CONTROL_HZ


@configclass
class GoalkeeperNewtonPlayEnvCfg(GoalkeeperNewtonBatchEnvCfg):
    scene: GoalkeeperNewtonSceneCfg = GoalkeeperNewtonBatchEnvCfg().scene.replace(num_envs=len(PLAY_SKILLS))
    side: str = "alternate"
    full_episode: bool = False


class GoalkeeperNewtonPlayEnv(GoalkeeperNewtonEnv):
    default_cfg_type = GoalkeeperNewtonPlayEnvCfg
    cfg: GoalkeeperNewtonPlayEnvCfg

    def _configure_backend(self, cfg: GoalkeeperNewtonPlayEnvCfg) -> None:
        if cfg.skills != PLAY_SKILLS or cfg.scene.num_envs != len(PLAY_SKILLS):
            raise ValueError("Playback requires one world each of sidestep, dive, and jump, in that order")
        if torch.device(cfg.sim.device).type != "cuda":
            raise ValueError("Native Newton skill playback requires a CUDA device")
        if cfg.side not in ("left", "right", "alternate"):
            raise ValueError("Playback side must be left, right, or alternate")
        super()._configure_backend(cfg)

    def _init_sim(self, render_mode=None, **kwargs):
        super()._init_sim(render_mode, **kwargs)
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

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated, truncated = super()._get_dones()
        self.extras["episode"] = self.episode_counts.clone()
        if self.cfg.full_episode:
            return terminated, truncated
        # finish_control has already advanced the frame through this control window.
        recovery_finished = self.core._frame - self.core._start >= ACTIVE_STEPS + RECOVERY_STEPS
        return terminated, truncated | (recovery_finished & ~terminated)


@contextmanager
def open_skill_play_task(*, seed, randomize, urdf, device, side, imitation_mode=KEEPER_V1, reward_profile=FIFTY_HZ,
                         full_episode=False):
    """Open the playback task in the caller's active Isaac Lab application."""
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(NEWTON_PLAY_TASK_ID, device=str(device), use_fabric=False)
    cfg.seed, cfg.randomize, cfg.urdf, cfg.side = seed, randomize, urdf, side
    if randomize:
        from shoumen.sim.tracker_dr import DEFAULT_PRESET, request
        cfg.tracker_dr = request(DEFAULT_PRESET)
    cfg.full_episode = full_episode
    cfg.imitation_mode = imitation_mode
    cfg.reward_profile = reward_profile
    cfg.sample_gap_commands = False
    task = gym.make(NEWTON_PLAY_TASK_ID, cfg=cfg)
    try:
        yield task.unwrapped
    finally:
        task.close()
