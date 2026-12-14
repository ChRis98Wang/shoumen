"""Train a goalkeeper skill on the T1 articulations shown in the Kit stage."""

from contextlib import contextmanager
import math
from pathlib import Path

import gymnasium as gym
from gymnasium.envs.registration import load_env_creator
import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_newton.physics import NewtonCfg, XPBDSolverCfg
from isaaclab_physx.physics import PhysxCfg

from shoumen.learning.imitation import LEGACY
from shoumen.learning.reward_profiles import GRIP_PROFILES, GRIP_V2, PAPER_V1
from shoumen.sim.gpu_task import T1GPUEnv
from shoumen.sim.low_level import CONTROL_HZ, EPISODE_STEPS, PHYSICS_HZ

from . import NEWTON_BATCH_TASK_ID, PHYSX_BATCH_TASK_ID
from .goalkeeper_env_cfg import GoalkeeperManagerEnvCfg, GoalkeeperNewtonEnvCfg, training_overview


class GoalkeeperManagerEnv(ManagerBasedRLEnv):
    cfg: GoalkeeperManagerEnvCfg
    episode_seconds = EPISODE_STEPS / CONTROL_HZ
    record_evaluation = False
    physics_diagnostics = None
    default_cfg_type = GoalkeeperNewtonEnvCfg

    def __init__(self, cfg: GoalkeeperManagerEnvCfg | None = None, render_mode: str | None = None,
                 *, env_cfg_entry_point: str | None = None, **kwargs):
        if cfg is None:
            cfg_type = load_env_creator(env_cfg_entry_point) if env_cfg_entry_point else self.default_cfg_type
            cfg = cfg_type()
        cfg = cfg.copy()
        if cfg.sim.dt != 1 / PHYSICS_HZ or cfg.episode_length_s != self.episode_seconds:
            raise ValueError(f"Expected 1 kHz T1 physics and a {self.episode_seconds:g} s episode")
        cfg.urdf = Path(cfg.urdf).expanduser().resolve(strict=True)
        cfg.scene.robot.spawn.asset_path = str(cfg.urdf)
        self._configure_backend(cfg)
        if getattr(cfg.sim, "default_visualizer_cfg", None) is None:
            overview = training_overview(cfg.scene.num_envs, cfg.scene.env_spacing)
            if hasattr(cfg.sim, "default_visualizer_cfg"):
                cfg.sim.default_visualizer_cfg = overview
            else:
                cfg.viewer.eye, cfg.viewer.lookat, cfg.viewer.origin_type = overview.eye, overview.lookat, "world"
        self._full_reset = False
        self._reset_seed = self._reset_side = None
        super().__init__(cfg, render_mode, **kwargs)

    def _configure_backend(self, cfg):
        ground = cfg.scene.ground.spawn
        if isinstance(cfg.sim.physics, NewtonCfg):
            if not isinstance(cfg.sim.physics.solver_cfg, XPBDSolverCfg):
                raise ValueError("The Newton T1 skills require XPBD")
            ground.size = (cfg.scene.env_spacing, cfg.scene.env_spacing, ground.size[2])
        elif isinstance(cfg.sim.physics, PhysxCfg):
            span = math.ceil(math.sqrt(cfg.scene.num_envs)) * cfg.scene.env_spacing + 4.0
            ground.size = (max(ground.size[0], span), max(ground.size[1], span), ground.size[2])
        else:
            raise ValueError("Choose Newton XPBD or PhysX for the T1")

    def _init_sim(self):
        # Contact allocation is a solver setting, independent of USD cloning.
        # Request forces before the scene's initial SimulationContext.reset().
        if isinstance(self.cfg.sim.physics, NewtonCfg):
            from shoumen.sim.newton_feedback import prepare_newton_contacts

            prepare_newton_contacts(self.sim.physics_manager)
        super()._init_sim()

    def load_managers(self):
        # Observation manager probes the shape of every term at construction.
        self._initialize_runtime()
        super().load_managers()

    def _make_body(self):
        if isinstance(self.cfg.sim.physics, NewtonCfg):
            from shoumen.sim.newton_feedback import T1NewtonBody

            return T1NewtonBody(self)
        from shoumen.sim.physx_feedback import T1PhysxBody

        return T1PhysxBody(self)

    def _initialize_runtime(self):
        self._lanes = torch.arange(self.num_envs, device=self.device)
        # Apply closed-loop joint effort and sample physical contacts every millisecond.
        self.sim.physics_manager.set_decimation(1)
        self._physics_handles_decimation = False
        self.robot = self.scene.articulations["robot"]
        self.body = self._make_body()
        self._settle_initial_pose()
        args = dict(skills=self.cfg.skills or (self.cfg.skill,), seed=self.cfg.seed, randomize=self.cfg.randomize,
                    device=self.device, physics=self.body, imitation_mode=self.cfg.imitation_mode)
        if self.cfg.reward_profile in GRIP_PROFILES:
            from shoumen.sim.grip_task import T1GripGPUEnv
            from shoumen.sim.grip_v2 import PreparedGripEnv

            task = PreparedGripEnv if self.cfg.reward_profile == GRIP_V2 else T1GripGPUEnv
            self.core = task(self.num_envs, sample_gap_commands=self.cfg.sample_gap_commands, **args)
        else:
            self.core = T1GPUEnv(self.num_envs, **args)

    def _settle_initial_pose(self) -> None:
        data = self.robot.data
        root_pose = data.default_root_pose.torch.clone()
        root_pose[:, :3] += self.scene.env_origins
        self.robot.write_root_pose_to_sim_index(root_pose=root_pose)
        self.robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch)
        self.robot.write_joint_state_to_sim_index(position=data.default_joint_pos.torch,
                                                  velocity=data.default_joint_vel.torch)
        self.sim.forward()
        target = self.body.stance.expand(self.num_envs, -1)
        for tick in range(1, PHYSICS_HZ // 2 + 1):
            self.body.control(target)
            self.scene.write_data_to_sim()
            self.sim.step(render=self.sim.has_gui and tick % self.cfg.sim.render_interval == 0)
            self.scene.update(dt=self.physics_dt)
        self.body.capture_initial()

    @property
    def step_dt(self) -> float:
        return 1 / CONTROL_HZ

    def lane_ids(self, ids):
        if ids is None or isinstance(ids, slice):
            return self._lanes if ids is None else self._lanes[ids]
        return torch.as_tensor(ids, device=self.device, dtype=torch.long)

    def on_physics_tick(self):
        """Hook for ball/contact measurements after a completed solve."""

    def augment_info(self, info):
        """Add task-specific evidence before the managers reset terminated lanes."""

    def reset(self, env_ids=None, *, seed=None, options=None):
        side = (options or {}).get("side")
        if isinstance(side, torch.Tensor):
            if side.shape != (self.num_envs,) or not ((side == 1) | (side == -1)).all():
                raise ValueError("Expected one left (+1) or right (-1) command per environment")
            side = side.to(device=self.device, dtype=torch.long)
        elif side not in (None, -1, 1):
            raise ValueError("options['side'] must be -1, 1 or None")
        self.extras = {}
        self._full_reset = env_ids is None or (isinstance(env_ids, slice) and env_ids == slice(None))
        if not self._full_reset and not self.core._ready:
            raise RuntimeError("Reset all environments once before selecting individual lanes")
        self._reset_seed, self._reset_side = seed, side
        try:
            return super().reset(env_ids=env_ids, seed=seed, options=options)
        finally:
            self._full_reset = False
            self._reset_seed = self._reset_side = None

    def step(self, action):
        self.extras = {}
        nominal_decimation = self.cfg.decimation
        try:
            return super().step(action)
        finally:
            self.cfg.decimation = nominal_decimation

    def _episode_reset_side(self, env_ids):
        return self._reset_side

    def reset_commands(self, env_ids):
        side = self._episode_reset_side(env_ids)
        if self._full_reset:
            self.core.reset_buffers(seed=self._reset_seed, side=side)
        else:
            mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            mask[env_ids] = True
            self.core._reset_episodes(mask, side=side)


@contextmanager
def open_physx_task(num_envs, *, skills, seed, randomize, urdf, device, imitation_mode=LEGACY):
    """Open the Gym-registered PhysX task in the caller's active Isaac Lab application."""
    with _open_native_task(PHYSX_BATCH_TASK_ID, num_envs, skills, seed, randomize, urdf, device, imitation_mode) as env:
        yield env


@contextmanager
def open_native_newton_task(num_envs, *, skills, seed, randomize, urdf, device, imitation_mode=LEGACY,
                            reward_profile=PAPER_V1, tracker_dr=None, external_scoring=False):
    """Open the Gym-registered Newton task in the caller's active Isaac Lab application."""
    with _open_native_task(NEWTON_BATCH_TASK_ID, num_envs, skills, seed, randomize, urdf, device, imitation_mode,
                           reward_profile, tracker_dr, external_scoring) as env:
        yield env


@contextmanager
def _open_native_task(task_id, num_envs, skills, seed, randomize, urdf, device, imitation_mode,
                      reward_profile=PAPER_V1, tracker_dr=None, external_scoring=False):
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(task_id, device=str(device), num_envs=num_envs, use_fabric=False)
    cfg.skills = (skills,) if isinstance(skills, int) else tuple(skills)
    cfg.seed, cfg.randomize, cfg.urdf = seed, randomize, urdf
    cfg.imitation_mode = imitation_mode
    cfg.reward_profile = reward_profile
    cfg.tracker_dr = tracker_dr
    if external_scoring:
        # The RSL collector rejects invalid transitions before advancing the
        # scorer. Independent evaluation also scores the pre-reset signals once.
        from .mdp.rewards import paper_reward

        cfg.rewards.skill.func = paper_reward
    task = gym.make(task_id, cfg=cfg)
    try:
        env = task.unwrapped
        if env.sim.has_gui:
            import omni.usd

            joint_path = "/World/envs/env_0/Robot/Physics/FL_KNEE_Joint"
            if env.sim.stage.GetPrimAtPath(joint_path).IsValid():
                omni.usd.get_context().get_selection().set_selected_prim_paths([joint_path], True)
        yield env
    finally:
        task.close()
