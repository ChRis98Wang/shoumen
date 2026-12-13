"""Isaac Lab direct environment with native T1 Newton state and controls."""

import gymnasium as gym
import torch

from isaaclab.envs import DirectRLEnv
from isaaclab_newton.physics import NewtonCfg, XPBDSolverCfg

from shoumen.sim.low_level import CONTROL_HZ, EPISODE_STEPS, PHYSICS_HZ, LowLevelEnv

from .env_cfg import GoalkeeperEnvCfg


class GoalkeeperEnv(DirectRLEnv):
    """Run a checkpoint on one native T1 world using Isaac Lab's physics loop.

    Observations use Isaac Lab's batched `policy` group. The default same-step
    autoreset returns the next initial observation; terminal observations are
    returned in `info["final_observation"]` when compute_final_obs is enabled.
    With auto_reset disabled, reset explicitly after a terminal transition.
    """

    def __init__(self, cfg: GoalkeeperEnvCfg | None = None, render_mode: str | None = None,
                 *, env_cfg_entry_point: str | None = None, shoumen_ppo_cfg_entry_point: str | None = None,
                 **kwargs):
        if cfg is None:
            cfg_type = GoalkeeperEnvCfg
            if env_cfg_entry_point:
                cfg_type = gym.envs.registration.load_env_creator(env_cfg_entry_point)
            cfg = cfg_type()
        if cfg.scene.num_envs != 1:
            raise ValueError("T1 XPBD supports exactly one environment in this process")
        if cfg.sim.device != "cpu":
            raise ValueError("T1 XPBD requires cfg.sim.device='cpu'")
        if not isinstance(cfg.sim.physics, NewtonCfg) or not isinstance(cfg.sim.physics.solver_cfg, XPBDSolverCfg):
            raise ValueError("T1 skills require the Isaac Lab Newton XPBD backend")
        if cfg.sim.dt != 1 / PHYSICS_HZ or cfg.episode_length_s != EPISODE_STEPS / CONTROL_HZ:
            raise ValueError("T1 skills require the native 1 kHz physics step and 10 s episode limit")
        self._reset_side = self._reset_seed = None
        super().__init__(cfg, render_mode, **kwargs)

    @property
    def step_dt(self) -> float:
        return 1 / CONTROL_HZ

    @property
    def max_episode_length(self) -> int:
        return EPISODE_STEPS

    def _setup_scene(self):
        self.core = LowLevelEnv(self.cfg.skill, self.cfg.seed, self.cfg.randomize, self.cfg.urdf,
                                scene_setup=self.cfg.scene_setup, imitation_mode=self.cfg.imitation_mode)
        self.core.build_scene(self.sim)

    def _init_sim(self, render_mode=None, **kwargs):
        super()._init_sim(render_mode, **kwargs)
        # An actuator and contact measurement are required at every 1 ms tick.
        self.sim.physics_manager.set_decimation(1)
        self._physics_handles_decimation = False
        self.core.initialize_scene()

    def reset(self, *, seed=None, options=None):
        side = None if options is None else options.get("side")
        if side not in (None, -1, 1):
            raise ValueError("options['side'] must be -1, 1 or None")
        self.extras = {}
        resolved_seed = self.seed(seed) if seed is not None else None
        self._reset_side, self._reset_seed = side, resolved_seed
        try:
            observations, extras = super().reset(options=options)
        finally:
            self._reset_side = self._reset_seed = None
        return observations, {**extras, "episode_parameters": self.core.episode_parameters}

    def step(self, action):
        if self.core.done:
            raise RuntimeError("Call reset() before stepping a new episode")
        action = torch.as_tensor(action)
        if action.shape != (1, 12):
            raise ValueError("Expected a single batched action with shape (1, 12)")
        self.extras = {}
        nominal_decimation = self.cfg.decimation
        # 1000/30 is fractional. The base loop runs 33, 33, then 34 steps,
        # matching the original integer deadlines without accumulating drift.
        self.cfg.decimation = self.core.next_substeps
        try:
            observations, reward, terminated, truncated, extras = super().step(action.detach())
        finally:
            self.cfg.decimation = nominal_decimation
        return observations, reward, terminated.clone(), truncated.clone(), extras

    def _pre_physics_step(self, actions):
        self._window = self.core.begin_control(actions[0].numpy())
        self.actions = actions

    def _apply_action(self):
        if self._window.torque is not None:
            self.core.observe_physics_tick(self._window)
        self.core.apply_control(self._window)

    def _get_dones(self):
        self.core.observe_physics_tick(self._window)
        observation, self._reward, terminated, truncated, info = self.core.finish_control(self._window)
        self._observation = torch.from_numpy(observation).unsqueeze(0)
        self.extras.update(info)
        return torch.tensor([terminated], device=self.device), torch.tensor([truncated], device=self.device)

    def _get_rewards(self):
        return torch.tensor([self._reward], dtype=torch.float32, device=self.device)

    def _get_observations(self):
        return {"policy": self._observation}

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        observation = self.core.reset(self._reset_side, seed=self._reset_seed)
        self._observation = torch.from_numpy(observation).unsqueeze(0)

    def _reset_envs_from_buffer(self):
        if self.cfg.auto_reset:
            reset_ids = super()._reset_envs_from_buffer()
            if "final_obs" in self.extras:
                self.extras["final_observation"] = self.extras["final_obs"]
            return reset_ids
        if self.cfg.compute_final_obs and self.core.done:
            terminal = self._compute_observations()
            self.extras["final_obs"] = terminal
            self.extras["final_observation"] = terminal
        return self.reset_buf.new_empty(0, dtype=torch.int32)
