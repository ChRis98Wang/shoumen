"""Inspect the actual cloned PhysX articulations through the manager UI."""

from pathlib import Path
from isaaclab.envs import ManagerBasedRLEnv

from .inspect_cfg import GoalkeeperInspectEnvCfg


class GoalkeeperInspectEnv(ManagerBasedRLEnv):
    def __init__(self, cfg=None, render_mode=None, **kwargs):
        cfg = cfg.copy() if cfg is not None else GoalkeeperInspectEnvCfg()
        cfg.scene.robot.spawn.asset_path = str(Path(cfg.urdf).expanduser().resolve(strict=True))
        super().__init__(cfg, render_mode, **kwargs)
