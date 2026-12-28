"""Eligibility, reward isolation and transfer checks, without a simulator launch."""


import pytest
import torch

from scripts.ego_planner import parse_args
from shoumen.ego_training import init_keeper_actor
from shoumen.learning.planner import SKILLS, make_policy
from shoumen.learning.save_objective import SaveTiming, objective_identity
from shoumen.planner_run import CHECKPOINT_FORMAT, planner_task
from test_keeper_timing import _rollout


def test_timing_target_delay_exemption_and_reliability():
    obj = SaveTiming("cpu")
    rollout = _rollout([-220., -20., 0., 180., 180., -20., -20.], wait=True)
    rollout[-2][0, 4] = True
    rollout[0][-1, 5, [94, 125, 156]] += 1.
    rollout[0][-1, 6, 124] = float("nan")
    diagnostics = dict(reward_mean=0.)
    obj.shape_rollout(rollout, diagnostics)
    r = rollout[6][-1]
    assert r[0] == pytest.approx(-.12, abs=1e-4)
    assert r[1] == pytest.approx(.5, abs=1e-4)
    assert 0. < r[2] < r[1]
    assert r[3] == pytest.approx(-.40, abs=1e-4)
    assert 0 <= r[4] < .001 and r[5] < .01 and r[6] == 0.
    assert diagnostics["save_timing"]["late_exempt"] == 1
    assert diagnostics["save_timing"]["scored"] == 6


def test_previous_wait_across_rollouts_and_occlusion_but_never_reset():
    obj = SaveTiming("cpu")
    prior = _rollout([180.] * 4, wait=True)
    prior[1].zero_()
    prior[0][1, :, 158] = 0.
    prior[-1][1, 1] = False
    prior[-2][1, 2] = True
    prior[-3][1, 3] = True
    obj.shape_rollout(prior, dict(reward_mean=0.))
    current = _rollout([180.] * 4)
    obj.shape_rollout(current, dict(reward_mean=0.))
    assert (current[6] < 0.).tolist() == [[True, False, False, False]]
    next_shot = _rollout([180.] * 4)
    obj.shape_rollout(next_shot, dict(reward_mean=0.))
    assert (next_shot[6] >= 0.).all()


def test_objective_resume_and_cli():
    assert objective_identity(None) is None
    previous = dict(identity=dict(save_reward=objective_identity("timing-clearance")))
    assert objective_identity(None, previous=previous) == previous["identity"]["save_reward"]
    assert "aim" not in objective_identity("capture")
    with pytest.raises(ValueError, match="resume"):
        objective_identity("combined", previous=previous)
    with pytest.raises(SystemExit):
        parse_args(["train", "--interception-reward", "--save-reward", "timing"])
    with pytest.raises(ValueError, match="one of"):
        objective_identity("clearance", interception=dict())


def test_actor_transfer_does_not_copy_critic_and_rejects_different_assets(tmp_path):
    source = make_policy(SKILLS["all"], ego_depth=True)
    fresh = make_policy(SKILLS["all"], ego_depth=True)
    initial = {k: v.clone() for k, v in fresh.state_dict().items()}
    low = dict(sidestep="s", jump="j", dive="d")
    meta = dict(task=planner_task("relative-depth"), observation_protocol="relative-depth-pool32-proprio-gru-v4",
                vision_mode="relative-depth", planner_reward="catch_v2", legacy_baseline=False,
                action_protocol="wait-for-relative-forecast-conditional-command-v1", skills=[0, 1, 2, 3],
                forecast_steps=[22, 23, 25], predictor_shape=[4, 52], obs_dim=205, action_dim=14,
                continuous_action_dim=13, planner_hz=10, control_hz=50, physics_hz=500, gap_command_m=[.2, .3],
                low_level_sha256=low, calibration_sha256="cal", actor_widths=[256, 128], activation="ELU")
    path = tmp_path / "source.pt"
    torch.save(dict(format=CHECKPOINT_FORMAT, identity=meta, updates=20_000, policy=source.state_dict()), path)
    assert parse_args(["train", "--init-keeper-actor", str(path)]).source is None
    info = init_keeper_actor(fresh, path, low, "cal")
    assert len(info["tensors"]) == 8
    for key, value in fresh.state_dict().items():
        state = source.state_dict() if key.startswith(("actor.", "mean.", "skill_head.")) else initial
        assert torch.equal(value, state[key])
    with pytest.raises(ValueError, match="low_level_sha256"):
        init_keeper_actor(fresh, path, dict(low, dive="other"), "cal")
    with pytest.raises(ValueError, match="calibration_sha256"):
        init_keeper_actor(fresh, path, low, "other")


def test_goal180_actor_transfer_only_from_verified_trio(tmp_path, monkeypatch):
    from shoumen import ego_training

    monkeypatch.setattr(ego_training, "CURVE_PROFILE", "goal180")
    source = make_policy(SKILLS["all"], ego_depth=True)
    fresh = make_policy(SKILLS["all"], ego_depth=True)
    parent = {k: str(i) * 64 for i, k in enumerate(("sidestep", "dive", "jump"))}
    current = {k: str(i + 3) * 64 for i, k in enumerate(parent)}
    meta = dict(task=planner_task("relative-depth"), observation_protocol="relative-depth-pool32-proprio-gru-v4",
                vision_mode="relative-depth", planner_reward="catch_v2", legacy_baseline=False,
                action_protocol="wait-for-relative-forecast-conditional-command-v1", skills=[0, 1, 2, 3],
                forecast_steps=[22, 23, 25], predictor_shape=[4, 52], obs_dim=205, action_dim=14,
                continuous_action_dim=13, planner_hz=10, control_hz=50, physics_hz=500, gap_command_m=[.2, .3],
                low_level_sha256=parent, calibration_sha256="cal", actor_widths=[256, 128], activation="ELU")
    path = tmp_path / "source.pt"
    torch.save(dict(format=CHECKPOINT_FORMAT, identity=meta, updates=20_000, policy=source.state_dict()), path)
    for wrong in (None, dict(parent, dive="e" * 64)):
        with pytest.raises(ValueError, match="low_level_sha256"):
            init_keeper_actor(fresh, path, current, "cal", curve_parent=wrong)
    info = init_keeper_actor(fresh, path, current, "cal", curve_parent=parent)
    assert info["curve_parent_sha256"] == parent and info["update"] == 20_000
    with pytest.raises(ValueError, match="calibration_sha256"):
        init_keeper_actor(fresh, path, current, "different", curve_parent=parent)
