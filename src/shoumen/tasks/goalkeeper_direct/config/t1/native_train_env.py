"""Train a goalkeeper skill on the T1 articulations shown in the Kit stage."""

from contextlib import contextmanager
import math
from pathlib import Path

import gymnasium as gym
from gymnasium.envs.registration import load_env_creator
import torch

from isaaclab.envs import DirectRLEnv
from isaaclab_newton.physics import NewtonCfg, XPBDSolverCfg
from isaaclab_physx.physics import PhysxCfg

from shoumen.learning.imitation import KEEPER_V1, LEGACY
from shoumen.learning.reward_profiles import FIFTY_HZ, GRIP_PROFILES, PAPER_V1, policy_observation_dim
from shoumen.sim.drive_window import DriveWindow
from shoumen.sim.gpu_physics import T1GPUStep
from shoumen.sim.gpu_task import T1GPUEnv
from shoumen.timing import CONTROL_HZ, EPISODE_STEPS, PHYSICS_HZ, SETTLING_TICKS

from . import NEWTON_BATCH_TASK_ID, PHYSX_BATCH_TASK_ID
from .native_train_cfg import GoalkeeperNativeEnvCfg, GoalkeeperNewtonEnvCfg, GoalkeeperPhysxEnvCfg, training_overview


class GoalkeeperNativeEnv(DirectRLEnv):
    cfg: GoalkeeperNativeEnvCfg
    episode_seconds = EPISODE_STEPS / CONTROL_HZ
    record_evaluation = False
    physics_diagnostics = None

    def __init__(self, cfg: GoalkeeperNativeEnvCfg | None = None, render_mode: str | None = None,
                 *, env_cfg_entry_point: str | None = None, **kwargs):
        if cfg is None:
            cfg_type = load_env_creator(env_cfg_entry_point) if env_cfg_entry_point else self.default_cfg_type
            cfg = cfg_type()
        cfg = cfg.copy()
        if (cfg.imitation_mode == KEEPER_V1) != (cfg.reward_profile == FIFTY_HZ):
            raise ValueError(f"{FIFTY_HZ} and {KEEPER_V1} must be used together")
        if cfg.sim.dt != 1 / PHYSICS_HZ or cfg.episode_length_s != self.episode_seconds:
            raise ValueError(f"Expected {PHYSICS_HZ} Hz T1 physics and a {self.episode_seconds:g} s episode")
        # Planner subclasses override step_dt and execute five low-level actions per decision.
        if cfg.decimation != round(self.step_dt * PHYSICS_HZ):
            raise ValueError("T1 decimation must agree with the configured control interval")
        cfg.urdf = Path(cfg.urdf).expanduser().resolve(strict=True)
        cfg.observation_space = policy_observation_dim({"reward_profile": cfg.reward_profile})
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

    def _init_sim(self, render_mode: str | None = None, **kwargs):
        super()._init_sim(render_mode, **kwargs)
        # Apply closed-loop joint effort and sample physical contacts every physics tick.
        self.sim.physics_manager.set_decimation(1)
        self._physics_handles_decimation = False
        self.robot = self.scene.articulations["robot"]
        self.body = self._make_body()
        self._settle_initial_pose()
        if self.cfg.reward_profile == FIFTY_HZ:
            self._drive_streaks = self.body._max_effort.new_zeros((2, self.num_envs, self.body._max_effort.numel()))
        args = dict(skills=self.cfg.skills or (self.cfg.skill,), seed=self.cfg.seed, randomize=self.cfg.randomize,
                    device=self.device, physics=self.body, imitation_mode=self.cfg.imitation_mode)
        if self.cfg.reward_profile in GRIP_PROFILES:
            from shoumen.sim.keeper_grip import make_grip_env

            self.core = make_grip_env(
                self.num_envs, prepared=self.cfg.reward_profile == FIFTY_HZ,
                sample_gap_commands=self.cfg.sample_gap_commands, **args,
            )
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
        for tick in range(1, SETTLING_TICKS + 1):
            self.body.control(target)
            self.scene.write_data_to_sim()
            self.sim.step(render=self.sim.has_gui and tick % self.cfg.sim.render_interval == 0)
            self.scene.update(dt=self.physics_dt)
        self.body.capture_initial()

    @property
    def step_dt(self) -> float:
        return 1 / CONTROL_HZ

    @property
    def max_episode_length(self) -> int:
        return EPISODE_STEPS

    def reset(self, *, seed=None, options=None):
        side = (options or {}).get("side")
        if isinstance(side, torch.Tensor):
            if side.shape != (self.num_envs,) or not ((side == 1) | (side == -1)).all():
                raise ValueError("Expected one left (+1) or right (-1) command per environment")
            side = side.to(device=self.device, dtype=torch.long)
        elif side not in (None, -1, 1):
            raise ValueError("options['side'] must be -1, 1 or None")
        self.extras = {}
        self._full_reset = True
        self._reset_seed, self._reset_side = seed, side
        try:
            return super().reset(seed=seed, options=options)
        finally:
            self._full_reset = False
            self._reset_seed = self._reset_side = None

    def step(self, action):
        self.extras = {}
        return super().step(action)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions
        self._control = self.core.begin_control(actions)
        if self.cfg.reward_profile == FIFTY_HZ:
            self.body.drive_window = DriveWindow(self.body._max_effort, self.body._max_velocity,
                                                 self.num_envs, self._control.substeps, self._drive_streaks)
        self._after_tick = False
        self._collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._airborne = torch.zeros_like(self._collision)
        if self.physics_diagnostics is not None:
            self.physics_diagnostics.begin_control(self.core._raw_target, self._control.substeps, self.body)

    def _apply_action(self) -> None:
        if self._after_tick:
            self._read_contacts()
        if self.physics_diagnostics is None:
            self._torque = self.body.control(self._control.filtered)
        else:
            self._torque = self.body.control(self._control.filtered, diagnostics=self.physics_diagnostics)
        self._after_tick = True

    def _read_contacts(self) -> torch.Tensor:
        contacts = self.body.contacts()
        if self.physics_diagnostics is not None:
            self.physics_diagnostics.sample(self.body, contacts)
        if self.cfg.reward_profile == FIFTY_HZ:
            self.body.drive_window.contact(contacts.loaded)
        self._collision |= contacts.self_contact
        self._airborne |= ~(contacts.loaded.any(dim=1) | contacts.nonfoot_ground)
        return contacts.loaded

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        loaded = self._read_contacts()
        window = T1GPUStep(self.body.feedback(), self._torque, loaded, self._collision, self._airborne)
        self._reward, terminated, truncated, info = self.core.finish_control(self._control, window)
        if self.cfg.reward_profile == FIFTY_HZ:
            if "grip_front_slip_mps" not in info:
                raise RuntimeError("50 Hz training requires front-foot Newton contact measurements")
            self.body.drive_window = None
        if self.record_evaluation:
            # DirectRLEnv resets done rows before step() returns. Preserve the
            # terminal height (a view into the articulation) and joint errors.
            info["base_z_m"] = info["base_z_m"].clone()
            info["joint_error_rad"] = window.feedback.q - self.body.stance
            info["base_velocity"] = window.feedback.base_velocity.clone()
        self.extras.update(info)
        return terminated, truncated

    def _get_rewards(self) -> torch.Tensor:
        return self._reward

    def _get_observations(self) -> dict[str, torch.Tensor]:
        return {"policy": self.core._observation()}

    def _episode_reset_side(self, env_ids):
        return self._reset_side if self._full_reset else None

    def _reset_idx(self, env_ids) -> None:
        super()._reset_idx(env_ids)
        self.body.reset(env_ids, seed=self._reset_seed)
        if self.cfg.reward_profile == FIFTY_HZ:
            self._drive_streaks[:, env_ids] = 0
        side = self._episode_reset_side(env_ids)
        if self._full_reset:
            self.core.reset_buffers(seed=self._reset_seed, side=side)
        else:
            mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            mask[env_ids] = True
            self.core._reset_episodes(mask, side=side)


class GoalkeeperPhysxEnv(GoalkeeperNativeEnv):
    default_cfg_type = GoalkeeperPhysxEnvCfg

    def _configure_backend(self, cfg: GoalkeeperPhysxEnvCfg) -> None:
        if not isinstance(cfg.sim.physics, PhysxCfg):
            raise ValueError("The PhysX T1 skill task requires Isaac Lab PhysX")
        ground = cfg.scene.ground.spawn
        span = math.ceil(math.sqrt(cfg.scene.num_envs)) * cfg.scene.env_spacing + 4.0
        ground.size = (max(ground.size[0], span), max(ground.size[1], span), ground.size[2])

    def _setup_scene(self) -> None:
        from shoumen.sim.physx_feedback import prepare_contact_reporting

        prepare_contact_reporting(self.scene)

    def _make_body(self):
        from shoumen.sim.physx_feedback import T1PhysxBody

        return T1PhysxBody(self)


class GoalkeeperNewtonEnv(GoalkeeperNativeEnv):
    default_cfg_type = GoalkeeperNewtonEnvCfg

    def _configure_backend(self, cfg: GoalkeeperNewtonEnvCfg) -> None:
        if not isinstance(cfg.sim.physics, NewtonCfg) or not isinstance(cfg.sim.physics.solver_cfg, XPBDSolverCfg):
            raise ValueError("The Newton T1 skill task requires the Isaac Lab Newton XPBD solver")
        ground = cfg.scene.ground.spawn
        ground.size = (cfg.scene.env_spacing, cfg.scene.env_spacing, ground.size[2])

    def _setup_scene(self) -> None:
        from shoumen.sim.newton_feedback import prepare_newton_contacts

        prepare_newton_contacts(self.sim.physics_manager)

    def _make_body(self):
        from shoumen.sim.newton_feedback import T1NewtonBody

        return T1NewtonBody(self)


@contextmanager
def open_physx_task(num_envs, *, skills, seed, randomize, urdf, device, imitation_mode=LEGACY):
    """Open the Gym-registered PhysX task in the caller's active Isaac Lab application."""
    with _open_native_task(PHYSX_BATCH_TASK_ID, num_envs, skills, seed, randomize, urdf, device, imitation_mode) as env:
        yield env


@contextmanager
def open_native_newton_task(num_envs, *, skills, seed, randomize, urdf, device, imitation_mode=KEEPER_V1,
                            reward_profile=FIFTY_HZ, tracker_dr=None):
    """Open the Gym-registered Newton task in the caller's active Isaac Lab application."""
    with _open_native_task(NEWTON_BATCH_TASK_ID, num_envs, skills, seed, randomize, urdf, device, imitation_mode,
                           reward_profile, tracker_dr) as env:
        yield env


@contextmanager
def _open_native_task(task_id, num_envs, skills, seed, randomize, urdf, device, imitation_mode,
                      reward_profile=PAPER_V1, tracker_dr=None):
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(task_id, device=str(device), num_envs=num_envs, use_fabric=False)
    cfg.skills = (skills,) if isinstance(skills, int) else tuple(skills)
    cfg.seed, cfg.randomize, cfg.urdf = seed, randomize, urdf
    cfg.imitation_mode = imitation_mode
    cfg.reward_profile = reward_profile
    cfg.tracker_dr = tracker_dr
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
