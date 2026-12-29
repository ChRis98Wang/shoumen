"""Goal180 PPO uses reliable relative key positions, without a new actor input."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from shoumen.ego_assets import check_training_sensor
from shoumen.learning import goal_curve
from shoumen.learning.goal_aim import GoalAimObjective, aim_identity
from shoumen.learning.planner import SKILLS, make_policy
from shoumen.learning.selection import SelectionObjective
from shoumen.perception.depth_cnn import walker_metadata
from test_keeper_timing import _rollout


@pytest.fixture
def aim(monkeypatch):
    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", "goal180")
    return GoalAimObjective("cpu")


@pytest.mark.parametrize("skill,slot,y,z", [(1, 124, .27, .32), (2, 155, .80, .55), (3, 93, .803, 1.07)])
def test_inverse_uses_own_horizon_and_reconstructs_both_sides(aim, skill, slot, y, z):
    rollout = _rollout([0., 0.], skill=skill)
    obs, action = rollout[0][0], rollout[1][0]
    for i, side in enumerate((1, -1)):
        obs[i, [94, 125, 156]] = .12 * side
        obs[i, slot+1:slot+3] = torch.tensor([side*y, z])
    keep, coeff, weight, _ = aim._aim(obs, action)
    assert keep.all() and (weight > 0).all()
    assert coeff[0, 0] == -coeff[1, 0] and coeff[0, 1] == coeff[1, 1]
    action[:, 5:7] = coeff
    diag = dict(reward_mean=0.)
    aim.shape_rollout(rollout, diag)
    assert diag["goal_aim"]["usable"] == 2
    assert max(diag["goal_aim"]["command_vs_forecast_mae_cm"]) < 1e-4


def test_reliable_forecast_moves_yz_and_keeps_other_heads_unchanged(aim):
    rollout = _rollout([0., 0.], skill=3)
    obs, actions = rollout[0][0], rollout[1][0]
    obs[:, [94, 125, 156]] = torch.tensor([[.78], [-.78]])
    obs[:, [95, 126, 157]] = 1.07
    policy = make_policy(SKILLS["all"], ego_depth=True)
    for i, side in enumerate((1., -1.)):
        with torch.no_grad():
            policy.mean.weight.zero_()
            policy.mean.bias[4:6] = torch.tensor([.25 * side, -6.])
        policy.zero_grad(set_to_none=True)
        loss = aim.auxiliary_loss(policy, obs[i:i+1], actions[i:i+1])
        loss.backward()
        grad = policy.mean.bias.grad
        assert grad.count_nonzero() == 2 and grad[4] * side < 0 and grad[5] < 0
        assert policy.log_std.grad is None and all(p.grad is None for p in policy.critic.parameters())


def test_wait_stale_receding_outside_conflict_and_invalid_do_not_teach_aim(aim):
    rollout = _rollout([0.] * 7, skill=3)
    obs, actions = rollout[0][0], rollout[1][0]
    obs[:, [94, 125, 156]] = .77
    obs[:, [95, 126, 157]] = .90
    actions[0] = 0.
    obs[1, 63] = .9
    obs[2, 0] = obs[2, 31] - .1
    obs[3, 95] = 1.35
    obs[4, 125] = -.7
    obs[5, 186] = 0.
    rollout[-1][0, 6] = False
    diag = dict(reward_mean=0.)
    aim.shape_rollout(rollout, diag)
    assert diag["goal_aim"] == dict(commits=4, usable=0, command_vs_forecast_mae_cm=None)
    policy = make_policy(SKILLS["all"], ego_depth=True)
    args = (policy, obs[:-1], actions[:-1])
    torch.testing.assert_close(aim.auxiliary_loss(*args), SelectionObjective("cpu").auxiliary_loss(*args))
    zero = aim.auxiliary_loss(policy, obs, torch.zeros_like(actions))
    assert zero.item() == 0.
    zero.backward()
    assert not policy.mean.bias.grad.any()


def test_version_and_strict_sensor_preflight(aim, monkeypatch):
    profile = aim_identity(None, {"selection": True}, None)
    previous = dict(identity=dict(goal_aim=profile))
    assert aim_identity(None, {}, None, previous) == profile
    assert aim_identity(None, {}, None, dict(identity={})) is None
    with pytest.raises(ValueError, match="resume"):
        aim_identity(False, {}, None, previous)
    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", "legacy")
    assert aim_identity(None, {}, None) is None
    with pytest.raises(ValueError, match="goal180"):
        aim_identity(True, {}, None)
    static = dict(people_trained=True, walking_people_trained=False)
    walking = dict(static, walking_people_trained=True)
    flags = dict(walking=True, curve_profile="goal180")
    for bad in (static, walking, dict(walking, **walker_metadata()) | {"goal_width_m": 1.5}):
        with pytest.raises(ValueError, match="walking-people"):
            check_training_sensor(bad, **flags)
    check_training_sensor(dict(walking, **walker_metadata()), **flags)
    check_training_sensor(static, walking=False, curve_profile="legacy")


def test_combined_launcher_has_no_legacy_fallback(tmp_path):
    root = Path(__file__).resolve().parents[1]
    kit = tmp_path / "python"
    kit.write_text('#!/bin/bash\nif [[ "$2" != "-c" ]]; then echo "$SHOUMEN_KEEPER_CURVE $SHOUMEN_EGO_TIMING $*"; fi\n')
    kit.chmod(0o755)
    cmd = ["bash", "scripts/ego_fast.sh", "goal180"]
    env = dict(os.environ, SHOUMEN_LAB31_PYTHON=str(kit), SHOUMEN_KEEPER_CURVE="legacy")
    for mode in ("smoke", "probe", "train"):
        line = subprocess.check_output([*cmd, mode, "--low-level-dir", "new"], cwd=root, env=env, text=True)
        assert "goal180 reactive" in line and "--walking-people" in line and "--save-reward combined" in line
        assert "--goal-aim" in line and "--require-people-training" in line
        if mode == "probe":
            assert "--lab31-probe --updates 2" in line and "--rollout-steps 80" in line
    line = subprocess.check_output([*cmd, "eval", "--people-ab"], cwd=root, env=env, text=True)
    assert "--people-ab" in line and "--people " not in line and "--tof-profile full" in line
    line = subprocess.check_output([*cmd, "no-ball"], cwd=root, env=env, text=True)
    assert "--paired" in line and "--walking-people" in line
    env.update(SHOUMEN_LAB31_PYTHON=sys.executable)
    lines = subprocess.check_output([*cmd, "prepare", "--dry-run"], cwd=root, env=env, text=True)
    assert "timing fast10" in lines and lines.count("--walking-people") == 7


@pytest.mark.parametrize("preset,timing,offsets", [
    ("goal180", "reactive", "17/18/20"), ("goal180-full", "reactive200", "22/23/25"),
])
def test_execution_presets_use_distinct_assets_and_keep_50hz_probe(tmp_path, preset, timing, offsets):
    root = Path(__file__).resolve().parents[1]
    kit = tmp_path / "python"
    kit.write_text('#!/bin/bash\nif [[ "$2" != "-c" ]]; then echo "$SHOUMEN_KEEPER_CURVE $SHOUMEN_EGO_TIMING $*"; fi\n')
    kit.chmod(0o755)
    cmd = ["bash", "scripts/ego_fast.sh", preset]
    env = dict(os.environ, SHOUMEN_LAB31_PYTHON=str(kit))
    line = subprocess.check_output([*cmd, "probe"], cwd=root, env=env, text=True)
    assert f"goal180 {timing} " in line and f"people-{preset}/predictor.pt" in line
    assert "--jump-timing --steady-roll" in line and "--rollout-steps 80" in line
    assert "--lab31-probe --updates 2" in line
    env.update(SHOUMEN_LAB31_PYTHON=sys.executable)
    lines = subprocess.check_output([*cmd, "prepare", "--dry-run"], cwd=root, env=env, text=True)
    assert f"control steps {offsets}" in lines and lines.count("--walking-people") == 7
