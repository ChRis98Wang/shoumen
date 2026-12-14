"""Exercise the official Planner managers and step lifecycle on CPU."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from isaaclab.managers import ActionManager, ObservationManager, RewardManager, TerminationManager

from shoumen.learning.planner import OBS_DIM
from shoumen.learning.shot_reward import CATCH, ShotReward
from shoumen.tasks.manager_based.goalkeeper.planner.planner_env import PlannerEnv, PlannerEnvCfg
from shoumen.tasks.manager_based.goalkeeper.planner.planner_pitch import PlannerPitchEnv, PlannerPitchEnvCfg


class _Scene(dict):
    num_envs = 5

    def write_data_to_sim(self):
        pass

    def update(self, dt):
        assert dt == 0.001


class _Planner(PlannerEnv):
    """Supply only simulated feedback while keeping Planner's public step and managers."""

    def __init__(self):
        self._is_closed = True
        self.render_enabled = False
        self.cfg = PlannerEnvCfg()
        self.cfg.compute_final_obs = False
        self.scene = _Scene(robot=object())
        self.sim = SimpleNamespace(
            device="cpu",
            is_playing=lambda: True,
            is_rendering=False,
            step=self.solve,
            consume_reset_request=lambda: False,
        )
        self.recorder_manager = SimpleNamespace(
            active_terms=[],
            record_pre_step=lambda: None,
            record_post_physics_decimation_step=lambda: None,
            record_pre_reset=lambda ids: None,
            record_post_reset=lambda ids: None,
        )
        self.command_manager = SimpleNamespace(compute=lambda dt: None)
        self.event_manager = SimpleNamespace(active_terms={})
        self.video_recorders = []
        self._physics_handles_decimation = False
        self._sim_step_counter = self.common_step_counter = 0
        self._command_gap = torch.full((self.num_envs,), 0.2)
        self.goal_tick = torch.zeros(self.num_envs, dtype=torch.long)
        self.robot_touch_tick = torch.zeros_like(self.goal_tick)
        self.max_bilateral_contact_ticks = torch.zeros_like(self.goal_tick)
        self.front_ball_touch_tick = torch.zeros((self.num_envs, 2), dtype=torch.long)
        self.front_ball_contact = torch.zeros_like(self.front_ball_touch_tick, dtype=torch.bool)
        self._active_ball = torch.ones(self.num_envs, dtype=torch.bool)
        self._visible_history = torch.zeros((self.num_envs, 6), dtype=torch.bool)
        self._track = None
        self.catching = True
        self._shot_reward = ShotReward(self.num_envs, self.device)
        self.episode_length_buf = torch.tensor([29, 4, 29, 4, 29])
        self.observations = torch.ones((self.num_envs, OBS_DIM))
        self.physics_ticks = self.read_ticks = 0
        self.window_feedback = []
        self.parked = []
        self.extras = {"stale": True}
        self.body = SimpleNamespace(
            stance=torch.zeros(12),
            control=self.control,
            reset=self.parked.append,
        )
        self.core = SimpleNamespace(
            _ready=False,
            _stance=self.body.stance,
            skill_ids=torch.zeros(self.num_envs, dtype=torch.long),
            _reset_episodes=lambda invalid: None,
        )
        self.action_manager = ActionManager(self.cfg.actions, self)
        self.observation_manager = ObservationManager(self.cfg.observations, self)
        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        self.reward_manager = RewardManager(self.cfg.rewards, self)
        self._configure_gym_env_spaces()
        self.core._ready = True

    def policy_observation(self):
        return self.observations

    def _submit(self, action):
        self.submitted = action.clone()
        return self._active_ball.clone(), action[:, 0] != 0

    def _begin_control(self):
        next_window = len(self.window_feedback)
        substeps = (33, 33, 34)[next_window]
        return SimpleNamespace(substeps=substeps, filtered=next_window), None, None

    def control(self, target):
        assert target == len(self.window_feedback)
        assert self.read_ticks == self.physics_ticks
        return self.physics_ticks + 1

    def solve(self, *, render):
        assert not render
        self.physics_ticks += 1

    def on_physics_tick(self):
        self.read_ticks += 1
        assert self.read_ticks == self.physics_ticks
        if self.read_ticks == 33:
            self.goal_tick[0] = 33
            self.robot_touch_tick[0] = 29
            self.front_ball_touch_tick[0, 0] = 29
            self.front_ball_contact[0, 0] = True
        elif self.read_ticks == 66:
            self.front_ball_contact[0] = False
            self.robot_touch_tick[0] = 0
        elif self.read_ticks == 100:
            self.goal_tick[4] = 100
            self.front_ball_touch_tick[4, 1] = 100

    def _finish_control(self, control, torque, bad_input, previous_midpoint, *, acquire):
        self.window_feedback.append((self.read_ticks, torque, acquire))
        reward = torch.full((self.num_envs,), float(len(self.window_feedback)))
        invalid = torch.tensor([False, self.read_ticks == 66, False, False, False])
        fell = torch.tensor([False, False, False, False, self.read_ticks == 100])
        held = torch.tensor([False, False, self.read_ticks == 100, False, False])
        return reward, fell, held, invalid

    def reset_ball(self, ids):
        self._active_ball[ids] = False

    def _reset_idx(self, ids):
        self.observations[ids] = -1.
        self.episode_length_buf[ids] = 0


class ManagerPlannerTests(unittest.TestCase):
    def test_solver_windows_autoreset_and_integrated_reward(self):
        env = _Planner()
        action = env.action_space.sample()
        obs, reward, terminated, timeout, info = env.step(action)

        self.assertEqual(env.action_manager.total_action_dim, 14)
        self.assertEqual(env.single_observation_space["policy"].shape, (205,))
        self.assertEqual(env.max_episode_length, 30)
        self.assertEqual(env.step_dt, 0.1)
        torch.testing.assert_close(env.submitted[:, 0], torch.tensor(action["skill"], dtype=torch.float32))
        torch.testing.assert_close(env.submitted[:, 1:13], torch.from_numpy(action["bezier"]).flatten(1))
        torch.testing.assert_close(env.submitted[:, 13:], torch.from_numpy(action["gap"]))
        self.assertEqual(env.window_feedback, [(33, 33, False), (66, 66, False), (100, 100, True)])
        self.assertEqual(env.physics_ticks, 100)
        self.assertEqual(env.common_step_counter, 1)
        self.assertNotIn("stale", info)
        self.assertEqual(len(env.parked), 1)
        self.assertEqual(env.parked[0].tolist(), [1])
        self.assertEqual(terminated.tolist(), [True, True, False, False, True])
        self.assertEqual(timeout.tolist(), [False, False, True, False, False])
        self.assertEqual(env.episode_length_buf.tolist(), [0, 0, 0, 5, 0])
        torch.testing.assert_close(
            reward, torch.tensor([1 - CATCH.goal_cost, 0, 6 + CATCH.final_hold_gain, 6, 6 - CATCH.fall_cost])
        )
        self.assertEqual(info["goal_tick"].tolist(), [33, 0, 0, 0, 100])
        self.assertEqual(info["robot_touch_tick"].tolist(), [29, 0, 0, 0, 0])
        self.assertEqual(info["front_ball_touch_tick"].tolist(), [[29, 0], [0, 0], [0, 0], [0, 0], [0, 100]])
        self.assertEqual(info["play"]["left_contact"].tolist(), [True, False, False, False, False])
        self.assertEqual(info["invalid_transition"].tolist(), [False, True, False, False, False])
        self.assertEqual(info["terminal_observation"][:, -1].tolist(), [1., 0., 1., 1., 1.])
        self.assertEqual(obs["policy"][:, -1].tolist(), [-1., -1., -1., 1., -1.])

    def test_flat_inputs_and_validation_before_solver(self):
        env = _Planner()
        with self.assertRaisesRegex(ValueError, "Expected"):
            env.step(torch.zeros((env.num_envs, 13)))
        malformed = torch.zeros((env.num_envs, 14))
        malformed[0, 0] = 0.5
        with self.assertRaisesRegex(RuntimeError, "Invalid planner action"):
            env.step(malformed)
        self.assertEqual(env.physics_ticks, 0)
        action = torch.zeros((env.num_envs, 14))
        env.step(action)
        torch.testing.assert_close(env.submitted, action)

    def test_pitch_replay_latches_each_solver_tick_and_restores_decimation(self):
        env = object.__new__(PlannerPitchEnv)
        callbacks = Mock()
        callbacks.control.side_effect = lambda target: target + 1.
        env.cfg = PlannerPitchEnvCfg()
        env.scene = _Scene(robot=object())
        env.sim = SimpleNamespace(device="cpu", is_playing=lambda: True, is_rendering=False, step=callbacks.solve)
        env.body = SimpleNamespace(control=callbacks.control)
        env.core = SimpleNamespace(action_dim=12)
        env.on_physics_tick = callbacks.read
        env.recorder_manager = Mock()
        env.event_manager = SimpleNamespace(active_terms={})
        env.observation_manager = Mock()
        env.video_recorders = []
        env.extras = {}
        env._physics_handles_decimation = False
        env._sim_step_counter = 0
        env.action_manager = ActionManager(env.cfg.actions, env)
        decimation = env.cfg.decimation
        target = torch.full((env.num_envs, 12), 0.4)

        torque = env.step_physics(target, ticks=7)

        self.assertEqual([name for name, _, _ in callbacks.mock_calls], ["control", "solve", "read"] * 7)
        torch.testing.assert_close(torque, target + 1.)
        self.assertEqual(env.cfg.decimation, decimation)

        env.sim.step.side_effect = RuntimeError("diagnostic solve failed")
        with self.assertRaisesRegex(RuntimeError, "diagnostic solve failed"):
            env.step_physics(target, ticks=1)
        self.assertEqual(env.cfg.decimation, decimation)
        self.assertFalse(env.action_manager.get_term("legs").absolute_targets)


if __name__ == "__main__":
    unittest.main()
