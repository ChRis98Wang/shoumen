"""10 Hz goalkeeper decisions executed by frozen, 30 Hz T1 skills in Newton."""

from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn.functional import one_hot

from isaaclab.utils.configclass import configclass

from shoumen.learning.front_pair import GAP_DEFAULT_M, append_gap_observation, decode_gap
from shoumen.learning.imitation import imitation_mode_from
from shoumen.learning.motion import STAND
from shoumen.learning.observations import planner_observation
from shoumen.learning.planner import ACTION_DIM, CONTROLS_PER_STEP, PLANNER_HZ
from shoumen.learning.planner_catch import CATCH_STABLE_CONTROL_SAMPLES, catch_evidence
from shoumen.learning.reward_profiles import GRIP_PROFILES, GRIP_V2, reward_profile_from
from shoumen.learning.rewards import PlannerRewardConfig, planner_reward
from shoumen.learning.shot_reward import (
    CATCH, CATCH_V2, SHOT_PROFILES, SHOT_V1, ShotReward, can_submit, measured_paper_reward,
)
from shoumen.play_skills import load_skill_actors
from shoumen.sim.gpu_physics import T1GPUStep
from shoumen.sim.low_level import ACTIVE_STEPS, CONTROL_HZ, PHYSICS_HZ
from shoumen.soccer.shooting import sample_shots

from .planner_mdp import (
    TICKS_PER_DECISION,
    PlannerActionsCfg,
    PlannerObservationsCfg,
    PlannerRewardsCfg,
    PlannerTerminationsCfg,
)
from .planner_pitch import PlannerPitchEnv, PlannerPitchEnvCfg


DEFAULT_SKILLS_RUN = Path("runs/leg50_kd1/paper_newton_gpu4096_grip_v1")


@configclass
class PlannerEnvCfg(PlannerPitchEnvCfg):
    """One launch per episode, one committed attempt per ball."""

    low_level_dir: str | None = None
    allow_legacy_skills: bool = False
    calibration: str = "runs/calibration/head_camera.json"
    vision_mode: str = "depth"
    planner_reward: str = SHOT_V1
    randomize: bool = True
    sample_gap_commands: bool = False
    episode_length_s: float = 3.0
    decimation: int = TICKS_PER_DECISION
    actions: PlannerActionsCfg = PlannerActionsCfg()
    observations: PlannerObservationsCfg = PlannerObservationsCfg()
    rewards: PlannerRewardsCfg = PlannerRewardsCfg()
    terminations: PlannerTerminationsCfg = PlannerTerminationsCfg()
    paper_reward: dict = asdict(PlannerRewardConfig())
    # Eq. (4) is at most 2 per control frame. Bound proximity shaping to 1 per shot.
    paper_reward_per_control_scale: float = 1.0 / (2 * 3 * CONTROL_HZ)
    retention_bonus: float = 1.0
    goal_penalty: float = 2.0
    fall_penalty: float = 1.0


class PlannerEnv(PlannerPitchEnv):
    default_cfg_type = PlannerEnvCfg
    cfg: PlannerEnvCfg
    episode_seconds = 3.0
    vision_modes = ("depth", "ego-depth", "oracle")

    def __init__(self, cfg=None, render_mode=None, **kwargs):
        cfg = (cfg or self.default_cfg_type()).copy()
        if cfg.decimation != TICKS_PER_DECISION:
            raise ValueError(f"Planner decisions require {TICKS_PER_DECISION} solver ticks")
        if cfg.vision_mode not in self.vision_modes:
            raise ValueError(f"vision_mode must be one of {self.vision_modes}")
        directory = cfg.low_level_dir
        if directory is None:
            directory = DEFAULT_SKILLS_RUN if (DEFAULT_SKILLS_RUN / "progress.json").is_file() else Path("incoming/checkpoint")
        if not Path(directory).is_dir():
            raise ValueError("Supply the directory with the three frozen skills using --low-level-dir.")
        directory, actors, self.low_level_metadata = load_skill_actors(directory, fingerprint=True)
        self.low_level_directory = directory
        cfg.low_level_dir = str(directory)
        first = self.low_level_metadata["sidestep"]
        cfg.imitation_mode = imitation_mode_from(first)
        cfg.reward_profile = reward_profile_from(first)
        self.gap_conditioned = cfg.reward_profile in GRIP_PROFILES
        if cfg.planner_reward not in SHOT_PROFILES:
            raise ValueError("Unknown Planner reward")
        self.catching = cfg.planner_reward == CATCH_V2
        if self.catching:
            if not self.gap_conditioned:
                raise ValueError("catch_v2 requires three grip controllers")
            cfg.paper_reward_per_control_scale = CATCH.paper_scale
            cfg.retention_bonus = CATCH.hold_gain
            cfg.goal_penalty = CATCH.goal_cost
            cfg.fall_penalty = CATCH.fall_cost
        elif cfg.reward_profile == GRIP_V2:
            raise ValueError("Prepared grip_v2 skills require --planner-reward catch_v2")
        if not self.gap_conditioned and not cfg.allow_legacy_skills:
            raise ValueError("These skills use the old 436-input interface. Supply grip_v1 weights or select --legacy-baseline.")
        expected = 438 if self.gap_conditioned else 436
        if any(item["obs_dim"] != expected for item in self.low_level_metadata.values()):
            raise ValueError("The three skill checkpoints must share the expected observation layout.")
        self.low_level_actors = nn.ModuleList(actors).eval().requires_grad_(False)
        super().__init__(cfg, render_mode, **kwargs)

    def _configure_gym_env_spaces(self):
        super()._configure_gym_env_spaces()
        self.single_action_space = gym.spaces.Dict({
            "skill": gym.spaces.Discrete(4),
            "bezier": gym.spaces.Box(-1., 1., shape=(4, 3), dtype=np.float32),
            "gap": gym.spaces.Box(-1., 1., shape=(1,), dtype=np.float32),
        })
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)

    def _initialize_runtime(self):
        super()._initialize_runtime()
        self._planner_reward = PlannerRewardConfig(**self.cfg.paper_reward)
        self.low_level_actors.to(self.device)
        self._shot_rng = torch.Generator(device=self.device).manual_seed(self.cfg.seed)
        self._vision_rng = torch.Generator(device=self.device).manual_seed(self.cfg.seed ^ 0x3713)
        self._camera = None
        self._track = None
        self._initialize_vision()
        n = self.num_envs
        self._ball_history = torch.zeros(n, 6, 3, device=self.device)
        self._visible_history = torch.zeros(n, 6, device=self.device, dtype=torch.bool)
        self._oracle_sample = torch.zeros_like(self._ball_history[:, 0])
        self._oracle_exposure = torch.zeros(n, dtype=torch.float64, device=self.device)
        self._last_exposure = torch.full_like(self._oracle_exposure, -torch.inf)
        self._coefficients = torch.zeros(n, 12, device=self.device)
        self._command_gap = torch.full((n,), GAP_DEFAULT_M, device=self.device)
        self._catch_streak = torch.zeros(n, dtype=torch.long, device=self.device)
        self._held_once = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._shot_reward = ShotReward(n, self.device) if self.catching else None
        self._ticks = 0

    def _initialize_vision(self):
        if self.cfg.vision_mode == "depth":
            from shoumen.perception.planner_camera import PlannerHeadCamera

            self._camera = PlannerHeadCamera(self.body.model, self.cfg.calibration, randomize=self.cfg.randomize,
                                             generator=self._vision_rng)
        elif self.cfg.vision_mode == "ego-depth":
            from shoumen.perception.ego_depth import EgoBallTrack

            self._camera = self._make_ego_camera()
            self._track = EgoBallTrack(self.num_envs, self.device)

    def _make_ego_camera(self):
        from shoumen.perception.ego_camera import EgoDepthCamera

        return EgoDepthCamera(self.body.model, self.cfg.calibration, randomize=self.cfg.randomize,
                              generator=self._vision_rng)

    @property
    def step_dt(self):
        return 1 / PLANNER_HZ

    def on_physics_tick(self):
        super().on_physics_tick()
        self._ticks += 1

    def _ball_in_g(self):
        delta = self.ball_position + self.scene.env_origins - self.body.origin
        return (delta[:, None] @ self.body.axes).squeeze(1)

    def _capture(self, ids=None):
        if self._camera is None:
            rows = slice(None) if ids is None else ids
            self._oracle_sample[rows] = self._ball_in_g()[rows]
            self._oracle_exposure[rows] = self._ticks / PHYSICS_HZ
        else:
            self._camera.capture(self._ticks / PHYSICS_HZ, self.body.manager.get_state_0(),
                                 self.body.feedback().base_pose, self.body.origin, self.body.axes, ids)

    def _delivered(self, ids=None):
        rows = slice(None) if ids is None else ids
        if self._camera is None:
            points, stamp = self._oracle_sample[rows], self._oracle_exposure[rows]
            valid = received = torch.ones_like(stamp, dtype=torch.bool)
        else:
            observation = self._camera.buffer.read(self._ticks / PHYSICS_HZ)
            points, stamp = observation.points_g[rows], observation.captured_at[rows]
            valid, received = observation.valid[rows], observation.received[rows]
        fresh = received & (stamp > self._last_exposure[rows])
        self._last_exposure[rows] = torch.where(fresh, stamp, self._last_exposure[rows])
        if self._track is not None:
            self._track.push(points, stamp, fresh & valid, rows)
        return torch.where((fresh & valid)[:, None], points, 0.), fresh & valid

    def policy_observation(self):
        core = self.core
        phase = (core._frame - core._start).clamp(0, ACTIVE_STEPS).float() / ACTIVE_STEPS
        visual, valid = self._ball_history, self._visible_history
        if self._track is not None:
            visual, valid = self._track.features(self._ticks / PHYSICS_HZ)
        features = planner_observation(
            visual, valid, core._sensors[:, -6:, :12],
            core._sensors[:, -6:, 12:], core._targets[:, -6:], one_hot(core.skill_ids, 4).float(),
            self._coefficients, phase,
        )
        return append_gap_observation(features, self._command_gap, self.front_foot_distance)

    def reset(self, env_ids=None, *, seed=None, options=None):
        if env_ids is None or (isinstance(env_ids, slice) and env_ids == slice(None)):
            self._ticks = 0
        if seed is not None:
            self._shot_rng.manual_seed(seed)
            self._vision_rng.manual_seed(seed ^ 0x3713)
        return super().reset(env_ids=env_ids, seed=seed, options=options)

    def _reset_ball_for_episode(self, env_ids):
        if not env_ids.numel():
            return
        # A full batch of sampled states is indexed in lane order.
        if env_ids.numel() == self.num_envs:
            env_ids = self._lanes
        shots = sample_shots(env_ids.numel(), generator=self._shot_rng)
        self.reset_ball(env_ids, shots.position, shots.velocity, shots.angular_velocity)

    def reset_commands(self, ids):
        super().reset_commands(ids)
        if not ids.numel():
            return
        core = self.core
        core.skill_ids[ids] = STAND
        core._start[ids] = self.max_episode_length * CONTROLS_PER_STEP + 1
        core._points[ids] = core._initial_feet[ids].mean(1, keepdim=True).expand(-1, 5, -1)
        core._side[ids] = 0
        self._coefficients[ids] = 0.
        self._command_gap[ids] = GAP_DEFAULT_M
        if self.gap_conditioned:
            core._gap_command[ids] = GAP_DEFAULT_M
        self._catch_streak[ids] = 0
        self._held_once[ids] = False
        if self.catching:
            self._shot_reward.reset(ids)
        self._ball_history[ids] = 0.
        self._visible_history[ids] = False
        self._last_exposure[ids] = -torch.inf
        if getattr(self, "play_guides", None) is not None:
            self.play_guides.reset(ids)
        if self._track is not None:
            self._track.reset(ids)
        if self._camera is not None:
            self._camera.reset(self._ticks / PHYSICS_HZ, ids)
        self._capture(ids)
        point, valid = self._delivered(ids)
        self._ball_history[ids, -1] = point
        self._visible_history[ids, -1] = valid

    @torch.no_grad()
    def step(self, action):
        if isinstance(action, dict):
            skill, curve, gap = (torch.as_tensor(action[key], device=self.device, dtype=torch.float32)
                                for key in ("skill", "bezier", "gap"))
            if (skill.shape not in ((self.num_envs,), (self.num_envs, 1))
                    or curve.shape != (self.num_envs, 4, 3) or gap.shape != (self.num_envs, 1)):
                raise ValueError("Expected batched skill, bezier and gap actions from the planner Gym space")
            action = torch.cat((skill.reshape(-1, 1), curve.flatten(1), gap), dim=1)
        if (not isinstance(action, torch.Tensor) or action.shape != (self.num_envs, ACTION_DIM)
                or action.device != self.core._stance.device):
            raise ValueError("Expected [num_envs,14] on the simulation device")
        chosen = action[:, 0].long()
        torch._assert_async((action.isfinite().all() & (chosen == action[:, 0]).all() & (chosen >= 0).all()
                             & (chosen <= 3).all() & (action[:, 1:].abs() <= 1.00001).all()), "Invalid planner action")
        return super().step(action.float())

    def _submit(self, action):
        chosen = action[:, 0].long()
        core = self.core
        eligible = core.skill_ids == STAND
        if self.catching:
            if self._track is None:
                eligible &= can_submit(self._visible_history)
            else:
                _, valid = self._track.features(self._ticks / PHYSICS_HZ)
                eligible &= valid[:, -1].bool()
        commit = eligible & (chosen != STAND)
        core.skill_ids = torch.where(commit, chosen, core.skill_ids)
        coeff = action[:, 1:13]
        side, points = core._decode_curves(coeff.reshape(-1, 4, 3))
        core._side = torch.where(commit, side, core._side)
        core._points = torch.where(commit[:, None, None], points, core._points)
        preparation = CATCH.preparation_steps if self.catching else 0
        core._start = torch.where(commit, core._frame + preparation, core._start)
        self._coefficients = torch.where(commit[:, None], coeff, self._coefficients)
        self._command_gap = torch.where(commit, decode_gap(action[:, 13]), self._command_gap)
        if self.gap_conditioned:
            core._gap_command.copy_(self._command_gap)
        if getattr(self, "play_guides", None) is not None:
            # The planner commits between ticks. Include the measured starting pose.
            self.play_guides.update(self.body.feedback())
        return eligible, commit

    def _begin_control(self):
        core = self.core
        previous_midpoint = self.front_foot_positions.mean(1)
        obs = core._observation()
        bad_input = ~obs.isfinite().all(1)
        obs = obs.masked_fill(bad_input[:, None], 0.)
        actions = obs.new_zeros(self.num_envs, 12)
        for skill, actor in enumerate(self.low_level_actors, start=1):
            selected = core.skill_ids == skill
            actions[selected] = actor(obs[selected])
        bad_input |= ~actions.isfinite().all(1)
        actions.masked_fill_(bad_input[:, None], 0.)
        control = core.begin_control(actions)
        return control, bad_input, previous_midpoint

    def _finish_control(self, control, torque, bad_input, previous_midpoint, *, acquire):
        core = self.core
        measured = self.body.feedback()
        contacts = self.body.contacts()
        window = T1GPUStep(measured, torque, contacts.loaded, contacts.self_contact,
                           ~(contacts.loaded.any(1) | contacts.nonfoot_ground))
        _, _, _, low_info = core.finish_control(control, window)
        if acquire:
            self._capture()
        point, valid = self._delivered()
        self._ball_history = torch.cat((self._ball_history[:, 1:], point[:, None]), 1)
        self._visible_history = torch.cat((self._visible_history[:, 1:], valid[:, None]), 1)
        feet = self.front_foot_positions
        midpoint_velocity = (feet.mean(1) - previous_midpoint) * (PHYSICS_HZ / control.substeps)
        up = measured.rpy[:, 0].cos() * measured.rpy[:, 1].cos()
        fell = ((measured.base_pose[:, 2] - self.scene.env_origins[:, 2] < 0.16) | (up < 0.35))
        stable = (~fell) & (up >= 0.8)
        evidence = catch_evidence(feet, self.ball_position, self.ball_velocity - midpoint_velocity,
                                  self.bilateral_contact_ticks, self.scored, stable, measured.rpy[:, 2])
        self._catch_streak = torch.where(evidence & self._active_ball, self._catch_streak + 1, 0)
        held = self._catch_streak >= CATCH_STABLE_CONTROL_SAMPLES
        new_hold = held & ~self._held_once
        self._held_once |= held

        age = (core._frame - core._start).clamp(0, ACTIVE_STEPS)
        desired = (core._weights[age, 0, None, :] @ core._points).squeeze(1)
        measured_toe = core._local(measured.toe_positions).mean(1)
        if not self.gap_conditioned:  # Historical sidestep tracked its swing foot.
            swing = core._local(measured.toe_positions)[torch.arange(self.num_envs, device=self.device),
                                                       (core._side < 0).long()]
            measured_toe = torch.where((core.skill_ids == 1)[:, None], swing, measured_toe)
        velocity_g = (self.ball_velocity[:, None] @ self.body.axes).squeeze(1)
        paper = planner_reward(ball_position=self._ball_in_g(), ball_velocity=velocity_g,
                               toe_position=measured_toe, desired_toe_position=desired,
                               bezier_control_points=core._points[:, 1:], cfg=self._planner_reward)
        if self.catching:
            reward = self._shot_reward.step(
                feet=feet, ball=self.ball_position, committed=core.skill_ids != STAND,
                front_tick=self.front_ball_touch_tick, bilateral_ticks=self.max_bilateral_contact_ticks,
                first_hold=new_hold, scored=self.scored, fell=fell, paper=measured_paper_reward(paper),
                valid=self._active_ball & ~(bad_input | low_info["simulation_invalid"]),
            )
        else:
            reward = self.cfg.paper_reward_per_control_scale * paper.total + self.cfg.retention_bonus * new_hold
        invalid = (bad_input | low_info["simulation_invalid"] | ~reward.isfinite() |
                   ~self.ball_position.isfinite().all(1) | ~self.ball_velocity.isfinite().all(1))
        if getattr(self, "play_guides", None) is not None:
            self.play_guides.update(measured)
        return reward, fell, held, invalid
