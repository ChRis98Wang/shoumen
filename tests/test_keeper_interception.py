"""Full training contract without starting Kit or opening a user checkpoint."""

import json
from types import SimpleNamespace

import pytest
import torch

from scripts.ego_planner import _verify_assets, parse_args
from shoumen.learning.keeper_interception import (
    CaptureRewardMixin, InterceptionObjective, interception_identity, mirror_observation,
)
from shoumen.learning.planner import SKILLS, make_policy
from shoumen.onboard import _load_actor
from shoumen.perception.ego_tof import FmnCamera
from shoumen.planner_run import _load_checkpoint, train
from test_keeper_timing import _rollout
from test_planner_ppo import FakePlannerEnv
from test_planner_selection import scenes


def test_mirror_reflects_leg_blocks_but_preserves_sensor_time_and_gap():
    x = torch.arange(1., 206.)[None]
    y = mirror_observation(x)
    torch.testing.assert_close(mirror_observation(y), x)
    for j in range(6):
        s = j * 31
        assert y[0, s + 1] == (1 if j == 2 else -1) * x[0, s + 1]
        assert y[0, s + 3] == x[0, s + 3]
        for start in (s + 4, s + 19):
            assert y[0, start] == -x[0, start + 3]
            assert y[0, start + 11] == x[0, start + 8]
        assert y[0, s + 16] == -x[0, s + 16]
    torch.testing.assert_close(y[:, 62:66], x[:, 62:66])
    torch.testing.assert_close(y[:, 191:202:3], -x[:, 191:202:3])
    torch.testing.assert_close(y[:, 202:], x[:, 202:])


def test_both_direction_margins_from_one_sided_batch_without_critic_or_wait():
    policy = make_policy(SKILLS["all"], ego_depth=True)
    obj = InterceptionObjective("cpu")
    x, a = scenes()
    with torch.no_grad():
        policy.mean.weight.zero_()
    for bias in (-1., 1.):
        policy.zero_grad(set_to_none=True)
        with torch.no_grad():
            policy.mean.bias[4] = bias
        # Even with only right-side examples, always going right incurs a loss.
        loss = obj.auxiliary_loss(policy, x[3:], a[3:])
        loss.backward()
        assert policy.mean.bias.grad[4] * bias > 0
        assert policy.skill_head.bias.grad[0] == 0
        assert policy.log_std.grad is None
        assert all(p.grad is None for p in policy.critic.parameters())
    assert obj.auxiliary_loss(policy, x, torch.zeros_like(a)) == 0


def test_assets_only_fresh_settings_and_identity_checks(tmp_path):
    cli = ["train", "--assets-from", str(tmp_path), "--interception-reward"]
    with pytest.raises(SystemExit):
        parse_args(cli)
    (tmp_path / "latest.pt").write_text("not a checkpoint")
    cfg = dict(seed=111, num_envs=2048, rollout_steps=16, tof_batch=1024,
               predictor_sha256="p", calibration_sha256="c", low_level_sha256={"jump": "j"})
    launch = dict(low_level_directory=str(tmp_path), source_snapshot="launches/abc/source.zip")
    (tmp_path / "run.json").write_text(json.dumps(dict(training=cfg, launches=[launch])))
    args = parse_args(cli)
    assert (args.seed, args.num_envs, args.rollout_steps, args.tof_batch) == (111, 2048, 16, 1024)
    assert args.source is args.warm_start is args.init_dot_actor is args.resume is None
    assert args.calibration == tmp_path / "launches/abc/calibration.json"
    assert args.predictor == tmp_path / "predictor.pt"
    assets = dict(predictor=dict(sha256="p", calibration_sha256="c"), low_level={"jump": dict(sha256="j")})
    _verify_assets(tmp_path, assets)
    for group, key in (("predictor", "sha256"), ("predictor", "calibration_sha256"), ("low_level", "jump")):
        wrong = dict(assets, **{group: {**assets[group], key: {"sha256": "bad"}}})
        with pytest.raises(ValueError, match="Frozen asset mismatch"):
            _verify_assets(tmp_path, wrong)
    for opt in ("--resume", "--init-dot-actor", "--warm-start"):
        with pytest.raises(SystemExit):
            parse_args([*cli, opt, str(tmp_path / "latest.pt")])
    with pytest.raises(SystemExit):
        parse_args([*cli, "--no-selection-reward"])


class _Controls:
    num_envs = 3
    device = "cpu"

    def __init__(self):
        self.scene = SimpleNamespace(env_origins=torch.tensor([[2., -1., 0.]]).repeat(3, 1))
        self.ball_position = torch.tensor([[.45, .1, .4]]).repeat(3, 1)
        self.front_foot_positions = self.ball_position[:, None] + torch.tensor([[0., .11, 0.], [0., -.11, 0.]])
        self.body = SimpleNamespace(feedback=lambda: SimpleNamespace(
            toe_positions=self.front_foot_positions + self.scene.env_origins[:, None], rpy=torch.zeros(3, 3)))
        self.core = SimpleNamespace(skill_ids=torch.ones(3, dtype=torch.long))
        self._active_ball = torch.ones(3, dtype=torch.bool)
        self.scored = torch.zeros(3, dtype=torch.bool)

    def _reset_idx(self, ids):
        self.front_foot_positions[ids, :, 0] += 1
        self.ball_position[ids, 0] += 1

    def _run_control(self, acquire):
        self.ball_velocity = torch.zeros(3, 3)
        self.ball_velocity[:, 0] = 0. if acquire else -5.
        self.robot_touch_tick = torch.full((3,), int(acquire))
        self.bilateral_contact_ticks = torch.tensor([50, 0, 50]) * int(acquire)
        return torch.zeros(3), self.scored, self.scored, self.scored

    def step(self, action):
        reward = sum(self._run_control(acquire=j == 4)[0] for j in range(5))
        invalid = torch.tensor([False, False, True])
        self._reset_idx(torch.tensor([0, 2]))
        return {}, reward.masked_fill(invalid, 0.), invalid, torch.tensor([True, False, False]), {
            "metrics": {}, "max_bilateral_contact_ticks": torch.tensor([50, 50, 50]), "invalid_transition": invalid,
        }


class _WithCapture(CaptureRewardMixin, _Controls):
    pass


def test_capture_hooks_mask_invalid_preserve_final_credit_and_reset_only_ended_lanes():
    env = _WithCapture()
    assert env.step(None)[-1]["metrics"] == {}
    env.enable_capture_reward()
    for lane1 in (.25, 0.):
        _, reward, _, _, info = env.step(None)
        torch.testing.assert_close(reward, torch.tensor([1.15, lane1, 0.]))
        assert info["metrics"]["capture_reward_sum"] == pytest.approx(reward.sum())
        assert info["metrics"]["finished_bilateral_100ms"] == 1


def test_fresh_training_then_exact_resume_and_export(tmp_path):
    class Env(FakePlannerEnv):
        enabled = False

        def enable_capture_reward(self):
            self.enabled = True

        def reset(self, seed):
            result = super().reset(seed)
            self.obs.copy_(_rollout([0, 0])[0][0])
            self.initial = self.obs.clone()
            return result

        def step(self, action):
            obs, reward, term, trunc, info = super().step(action)
            self.obs.copy_(self.initial)
            if self.enabled:
                info["metrics"]["capture_reward_sum"] = torch.tensor(.5)
                reward += .25
            return obs, reward, term, trunc, info

    env = Env(tmp_path)
    env.cfg.tracker_dr = {"preset": "deploy", "disable": []}
    env._camera.dot_profile = FmnCamera.dot_profile
    env._camera.steps = torch.zeros(2)
    env._camera.profile_rng = torch.Generator().manual_seed(54672)
    app = SimpleNamespace(is_running=lambda: True)

    def run(name, *opts):
        out = tmp_path / name
        cli = ["train", "--out-dir", str(out), "--updates", "1", *opts]
        train(env, app, parse_args(cli), cli)
        return _load_checkpoint(out / "latest.pt")

    old = run("old", "--num-envs", "2", "--rollout-steps", "8")
    start = run("new", "--assets-from", str(tmp_path / "old"), "--interception-reward")
    resumed = run("continued", "--resume", str(tmp_path / "new/latest.pt"))
    assert old["run_id"] != start["run_id"]
    assert (old["updates"], start["updates"], resumed["updates"]) == (1, 1, 2)
    assert resumed["ppo_samples"] == 32
    assert start["identity"] == resumed["identity"]
    assert start["identity"]["catch_sha256"] == old["identity"]["catch_sha256"]
    assert "interception_reward" not in old["identity"]
    for ck in (start, resumed):
        row = ck["last_metric"]
        assert row["capture_reward_mean"] == pytest.approx(.25)
        assert row["timing"]["scored"] == row["decision_counts"]["commits"] > 0
        assert row["first_update_verification"]["finite_high_level_gradients"]
        assert row["first_update_verification"]["low_level_frozen_and_unchanged"]
        onboard = _load_actor(ck, env._track, "cpu")
        policy = make_policy(SKILLS["all"], ego_depth=True)
        policy.load_state_dict(ck["policy"])
        torch.testing.assert_close(onboard(env.obs), policy.act(env.obs, deterministic=True)[0])
    with pytest.raises(ValueError, match="interception_reward"):
        interception_identity(False, start["identity"]["selection_reward"], start)
    with pytest.raises(ValueError, match="interception_reward"):
        interception_identity(True, old["identity"]["selection_reward"], old)
