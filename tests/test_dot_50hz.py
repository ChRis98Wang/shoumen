"""Dot training on Keeper. No Kit, GPU, production weights or external data required."""

import json
from types import SimpleNamespace

import pytest
import torch

from scripts.ego_planner import parse_args
from shoumen.ego_training import PROFILE, check_rollout, init_dot_actor
from shoumen.learning.planner import SKILLS, make_policy, update_policy
from shoumen.learning.policy import PpoConfig
from shoumen.perception.ego_tof import FmnCamera
from shoumen.planner_run import CHECKPOINT_FORMAT, _load_checkpoint, planner_task, train
from test_planner_ppo import FakePlannerEnv


def test_defaults_and_mutually_exclusive_sources(tmp_path):
    args = parse_args(["train"])
    assert (args.num_envs, args.rollout_steps, args.tof_batch, args.seed) == (5120, 16, 4096, 1044)
    assert args.low_level_dir.name == "update_0030000"
    assert args.source is None and args.init_dot_actor is None
    for opts in (["--vision-mode", "oracle"], ["--tof-batch", "5121"],
                 ["--init-dot-actor", "old.pt", "--resume", "latest.pt"]):
        with pytest.raises(SystemExit):
            parse_args(["train", *opts])


def test_dot_import_is_actor_only_and_requires_matching_layout(tmp_path):
    old = make_policy(SKILLS["all"], ego_depth=True)
    fresh = make_policy(SKILLS["all"], ego_depth=True)
    initial = {k: v.clone() for k, v in fresh.state_dict().items()}
    with torch.no_grad():
        for param in old.parameters():
            param.fill_(0.123)
    meta = dict(task=planner_task("relative-depth"), observation_protocol="relative-depth-pool32-proprio-gru-v4",
                vision_mode="relative-depth", planner_reward="catch_v2", legacy_baseline=False,
                action_protocol="wait-for-relative-forecast-conditional-command-v1", skills=[0, 1, 2, 3],
                forecast_steps=[13, 14, 15], predictor_shape=[4, 52], obs_dim=205, action_dim=14,
                continuous_action_dim=13, planner_hz=10, control_hz=30, gap_command_m=[.2, .3],
                actor_widths=[256, 128], activation="ELU")
    path = tmp_path / "dot.pt"
    checkpoint = dict(format=CHECKPOINT_FORMAT, identity=meta, updates=600, policy=old.state_dict())
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="clock"):
        _load_checkpoint(path)
    report = init_dot_actor(fresh, path)
    assert len(report["tensors"]) == 8
    for k, v in fresh.state_dict().items():
        source = old.state_dict() if k.startswith(("actor.", "mean.", "skill_head.")) else initial
        torch.testing.assert_close(v, source[k], rtol=0, atol=0)
    meta["vision_mode"] = "privileged-ball"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="source changed"):
        init_dot_actor(fresh, path, report["sha256"])
    with pytest.raises(ValueError, match="vision_mode"):
        init_dot_actor(fresh, path)


def _rollout(steps=2):
    shape = (steps, 2)
    return (torch.zeros(*shape, 205), torch.zeros(*shape, 14), torch.zeros(shape), torch.zeros(shape),
            torch.zeros(*shape, 13), torch.zeros(shape), torch.zeros(shape), torch.zeros(shape, dtype=torch.bool),
            torch.zeros(shape, dtype=torch.bool), torch.ones(shape, dtype=torch.bool))


def test_dot_gating_and_invalid_rollouts():
    rollout = _rollout()
    obs, action = rollout[:2]
    terminated, truncated, valid = rollout[-3:]
    stats = dict(invalid_transitions=0, valid_ppo_samples=4)
    action[0, 0, 0] = 1
    with pytest.raises(ValueError, match="forecast gate"):
        check_rollout(rollout, stats)
    obs[0, 0, [158, 186]] = 1
    check_rollout(rollout, stats)
    assert stats["decision_counts"]["commits"] == 1
    with pytest.raises(ValueError, match="log_prob shape"):
        check_rollout((*rollout[:2], torch.zeros(2, 2, 1), *rollout[3:]), stats)
    valid[0, 0] = False
    with pytest.raises(ValueError, match="sample counts"):
        check_rollout(rollout, stats)
    stats.update(invalid_transitions=1, valid_ppo_samples=3)
    with pytest.raises(ValueError, match="terminal reset"):
        check_rollout(rollout, stats)
    terminated[0, 0] = True
    check_rollout(rollout, stats)
    assert stats["decision_counts"] == dict(eligible=0, commits=0, left=0, skills=[3, 0, 0, 0])
    assert stats["invalid_step_lane_examples"] == [[0, 0]]
    assert stats["invalid_fraction"] == .25 and stats["invalid_lanes"] == 1
    obs[1, 0, 0] = torch.nan
    with pytest.raises(FloatingPointError, match="Non-finite"):
        check_rollout(rollout, stats)
    valid.zero_()
    with pytest.raises(FloatingPointError, match="No valid"):
        check_rollout(rollout, dict(invalid_transitions=4, valid_ppo_samples=0))


def test_isolated_failure_cuts_only_its_lane_before_gae_and_ppo(monkeypatch):
    rollout = _rollout(3)
    obs, _, _, _, _, next_value, reward, terminated, _, valid = rollout
    obs[..., 0] = torch.arange(6).view(3, 2)
    valid[1, 0], terminated[1, 0] = False, True
    reward.fill_(1.)
    reward[1, 0] = 12345.
    next_value[0, 0] = 2.
    check_rollout(rollout, dict(invalid_transitions=1, valid_ppo_samples=5))

    def inspect_batch(policy, optimizer, x, actions, logs, values, advantages, returns, *args, **kwargs):
        assert x[:, 0].tolist() == [0., 1., 3., 4., 5.]
        # Lane zero bootstraps from the last good state. Lane one continues.
        torch.testing.assert_close(advantages, torch.tensor([2., 1.75, 1.5, 1., 1.]))
        torch.testing.assert_close(returns, advantages)

    monkeypatch.setattr("shoumen.learning.planner.ppo_update", inspect_batch)
    update_policy(None, None, rollout, PpoConfig(gamma=.5, gae_lambda=1.), None)


def test_resume_defaults_follow_archived_launch_and_allow_explicit_paths(tmp_path):
    parent = tmp_path / "last"
    parent.mkdir()
    checkpoint = parent / "latest.pt"
    checkpoint.touch()
    launch = dict(low_level_directory=str(tmp_path / "frozen"), source_snapshot="launches/abc/source.zip")
    config = dict(seed=123, num_envs=2048, rollout_steps=16, tof_batch=1024)
    (parent / "run.json").write_text(json.dumps(dict(training=config, launches=[launch])))
    cli = ["train", "--resume", str(checkpoint), "--updates", "341", "--out-dir", str(tmp_path / "new")]
    args = parse_args(cli)
    assert all(getattr(args, k) == v for k, v in config.items())
    assert args.low_level_dir == tmp_path / "frozen"
    assert args.predictor == parent / "predictor.pt"
    assert args.calibration == parent / "launches/abc/calibration.json"
    assert args.updates == 341
    explicit = parse_args([*cli, "--num-envs", "1024", "--calibration", str(tmp_path / "copy.json")])
    assert explicit.num_envs == 1024 and explicit.calibration == tmp_path / "copy.json"


def test_ego_ppo_freezes_skills_and_restores_camera(tmp_path):
    # Use the real rollout, PPO and checkpoint writer with a two-lane simulator stub.
    env = FakePlannerEnv(tmp_path)
    env.cfg.tracker_dr = {"preset": "deploy", "disable": []}
    cam = env._camera
    cam.dot_profile = FmnCamera.dot_profile
    cam.steps = torch.zeros(env.num_envs)
    cam.profile_rng = torch.Generator().manual_seed(54672)
    app = SimpleNamespace(is_running=lambda: True)
    out = tmp_path / "training"
    cli = ["train", "--out-dir", str(out), "--num-envs", "2", "--rollout-steps", "4", "--updates", "1"]
    args = parse_args(cli)
    train(env, app, args, cli)
    saved = _load_checkpoint(out / "latest.pt")
    assert saved["identity"]["ego_profile"] == PROFILE
    assert saved["identity"]["ego_depth"]["ramp_controls"] == 30000
    assert saved["identity"]["forecast_steps"] == [22, 23, 25]
    assert saved["control_transitions"] == 40 and saved["planner_decisions"] == 8
    checks = saved["last_metric"]["first_update_verification"]
    assert checks["finite_high_level_gradients"] and checks["low_level_frozen_and_unchanged"]
    assert checks["cnn_frozen_and_unchanged"] and checks["predictor_frozen_and_unchanged"]
    assert saved["last_metric"]["replay_rows"] == 8
    assert saved["last_metric"]["replay_absmax"] < 1.e-5
    cam.profile_rng.manual_seed(9)
    # On the resumed run inject one terminated failure in the first rollout.
    step = env.step

    def inject_failure(action):
        observation, reward, terminated, truncated, info = step(action)
        invalid = torch.tensor([env.steps == 2, False])
        info["invalid_transition"] = invalid
        truncated[invalid] = False
        reward[invalid] = 0.
        return observation, reward, terminated, truncated, info

    env.step = inject_failure
    args = parse_args(["train", "--resume", str(out / "latest.pt"), "--updates", "1",
                       "--out-dir", str(tmp_path / "continue")])
    train(env, app, args, cli)
    resumed = _load_checkpoint(args.out_dir / "latest.pt")
    assert torch.equal(resumed["tof_rng_state"], saved["tof_rng_state"])
    assert resumed["updates"] == 2 and resumed["control_transitions"] == 80
    assert cam.steps.tolist() == [20, 20]
    assert resumed["planner_decisions"] == 16 and resumed["ppo_samples"] == 15
    row = resumed["last_metric"]
    assert row["invalid_transitions"] == 1 and row["invalid_step_lane_examples"] == [[1, 0]]
    assert row["replay_rows"] == row["valid_ppo_samples"] == sum(row["decision_counts"]["skills"]) == 7
    assert row["first_update_verification"]["low_level_frozen_and_unchanged"]
    assert _load_checkpoint(out / "latest.pt")["updates"] == 1
