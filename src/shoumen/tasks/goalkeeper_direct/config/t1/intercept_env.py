"""Simulation-only T1 Teacher. The launch offset is measured in 30 Hz controls."""

import gymnasium as gym
import torch
from isaaclab.utils.configclass import configclass

from shoumen.learning.front_pair import decode_gap
from shoumen.learning.grip_v2 import GRIP
from shoumen.learning.intercept_features import pack_teacher_observation
from shoumen.learning.motion import STAND
from shoumen.learning.reward_profiles import GRIP_V2
from shoumen.learning.shot_curriculum import ShotCurriculum
from shoumen.learning.shot_reward import CATCH_V2

from .planner_env import PlannerEnv, PlannerEnvCfg


@configclass
class InterceptEnvCfg(PlannerEnvCfg):
    calibration: str = ""
    vision_mode: str = "oracle"
    planner_reward: str = CATCH_V2
    observation_space: int = 214
    action_space = gym.spaces.Dict({
        **PlannerEnvCfg().action_space.spaces, "delay": gym.spaces.Discrete(3),
    })
    adaptive_shots: bool = False


class InterceptEnv(PlannerEnv):
    default_cfg_type = InterceptEnvCfg

    def _configure_backend(self, cfg):
        super()._configure_backend(cfg)
        if (cfg.vision_mode != "oracle" or cfg.calibration or getattr(cfg, "predictor_path", None)
                or cfg.reward_profile != GRIP_V2 or cfg.planner_reward != CATCH_V2 or cfg.allow_legacy_skills):
            raise ValueError("Intercept requires simulator truth, prepared Grip V2 and catch_v2")
        cfg.observation_space = 214

    def _init_sim(self, *args, **kwargs):
        super()._init_sim(*args, **kwargs)
        self.curriculum = ShotCurriculum(self.device) if self.cfg.adaptive_shots else None
        self._shot_bins = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._trace = []

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self.curriculum is None or not len(env_ids):
            return
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        xyz, velocity, spin, bins = self.curriculum.draw(len(ids), self._shot_rng)
        self._shot_bins[ids] = bins
        self.reset_ball(ids, xyz, velocity, spin)
        self._capture(ids)
        self._ball_history[ids, -1] = self._oracle_sample[ids]

    def _get_observations(self):
        return {"policy": pack_teacher_observation(self, self._ball_history, self._visible_history)}

    def _submit(self, action):
        if isinstance(action, dict):
            values = [torch.as_tensor(action[k], device=self.device, dtype=torch.float32)
                      for k in ("skill", "bezier", "gap", "delay")]
            if any(v.shape[0] != self.num_envs or v.numel() != n * self.num_envs
                   for v, n in zip(values, (1, 12, 1, 1))):
                raise ValueError("Invalid skill, curve, gap or delay shape")
            action = torch.cat([v.reshape(self.num_envs, -1) for v in values], -1)
        if action.shape != (self.num_envs, 15) or action.device != self.core._stance.device:
            raise ValueError("Expected [num_envs,15] on the simulation device")
        skill, delay = action[:, 0].long(), action[:, 14].long()
        torch._assert_async((action.isfinite().all() & (action[:, 1:14].abs() <= 1.00001).all()
                             & (skill == action[:, 0]).all() & (skill >= 0).all() & (skill <= 3).all()
                             & (delay == action[:, 14]).all() & (delay >= 0).all() & (delay <= 2).all()),
                            "Invalid intercept command")
        core = self.core
        # Velocity is already measured at the first valid simulation sample.
        eligible = (core.skill_ids == STAND) & self._visible_history[:, -1]
        commit = eligible & (skill != STAND)
        core.skill_ids = torch.where(commit, skill, core.skill_ids)
        coeff = action[:, 1:13]
        side, points = core._decode_curves(coeff.reshape(-1, 4, 3))
        core._side = torch.where(commit, side, core._side)
        core._points = torch.where(commit[:, None, None], points, core._points)
        core._start = torch.where(commit, core._frame + GRIP.preparation_steps + delay, core._start)
        self._coefficients = torch.where(commit[:, None], coeff, self._coefficients)
        self._command_gap = torch.where(commit, decode_gap(action[:, 13]), self._command_gap)
        core._gap_command.copy_(self._command_gap)
        return eligible, commit

    def _run_control(self, acquire):
        result = super()._run_control(acquire=True)
        _, fell, _, invalid = result
        valid = self._active_ball & ~(self.robot_touched | self.scored | fell | invalid)
        self._trace.append((self._oracle_sample.clone(), valid))
        return result

    @torch.no_grad()
    def step(self, action):
        self._trace.clear()
        bins = self._shot_bins.clone() if self.curriculum is not None else None
        obs, reward, ended, truncated, info = super().step(action)
        # Baseline telemetry reads the last feature. Here nine extra features follow the gap.
        info["play"]["actual_gap_m"] = info["terminal_observation"][:, 204]
        info["ball_trace"], info["ball_trace_valid"] = (torch.stack(x, 1) for x in zip(*self._trace))
        if self.curriculum is not None:
            self.curriculum.update(bins, (ended | truncated) & ~info["invalid_transition"],
                                   ended)
        return obs, reward, ended, truncated, info
