"""Dot training on Keeper. No Kit, GPU, production weights or external data required."""

from types import SimpleNamespace

import pytest
import torch

from scripts.ego_planner import parse_args
from shoumen.ego_training import PROFILE, check_rollout, init_dot_actor
from shoumen.learning.planner import SKILLS, make_policy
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


def test_dot_gating_and_invalid_rollouts():
    obs = torch.zeros(2, 2, 205)
    action = torch.zeros(2, 2, 14)
    rollout = (obs, action, torch.zeros(2, 2), torch.zeros(2, 2), torch.zeros(2, 2, 13))
    action[0, 0, 0] = 1
    with pytest.raises(ValueError, match="forecast gate"):
        check_rollout(rollout, {"invalid_transitions": 0})
    obs[0, 0, [158, 186]] = 1
    stats = {"invalid_transitions": 0}
    check_rollout(rollout, stats)
    assert stats["decision_counts"]["commits"] == 1
    with pytest.raises(FloatingPointError):
        check_rollout(rollout, {"invalid_transitions": 1})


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
    args.resume = out / "latest.pt"
    args.out_dir = tmp_path / "continue"
    train(env, app, args, cli)
    resumed = _load_checkpoint(args.out_dir / "latest.pt")
    assert torch.equal(resumed["tof_rng_state"], saved["tof_rng_state"])
    assert resumed["updates"] == 2 and resumed["control_transitions"] == 80
    assert cam.steps.tolist() == [20, 20]
