"""Paper Planner protocol, skill commitment, gradients and deployment isolation."""

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

from scripts.pack_onboard import pack
from scripts.planner import _parse_args
from shoumen.learning.grip_v2 import GRIP
from shoumen.learning.imitation import VIDEO_V1
from shoumen.learning.planner import INTERCEPT_VALID, LAST_SKILL, SKILLS
from shoumen.planner_modes import PRIVILEGED_BALL, RELATIVE_DEPTH
from shoumen.planner_run import (
    _environment_identity, _load_checkpoint, launch_reward, make_env_policy, planner_task, train,
)
from shoumen.sim.grip_v2 import PreparedGripEnv
from shoumen.tasks.goalkeeper_direct.config.t1.paper_planner_env import PaperPlannerEnv, PaperPlannerEnvCfg
from shoumen.tasks.goalkeeper_direct.config.t1.planner_env import PlannerEnv

from test_front_pair import _GripPhysics
from test_planner_ppo import FakePlannerEnv


def test_privileged_is_explicit_and_registered_separately(tmp_path):
    args = ["train", "--out-dir", str(tmp_path)]
    with pytest.raises(SystemExit):
        _parse_args(args)
    args += ["--vision-mode", PRIVILEGED_BALL]
    opts = _parse_args(args)[1]
    assert opts.planner_reward == "paper" and opts.predictor is None
    for flags in (["--planner-reward", "catch_v2"], ["--predictor", "x"], ["--calibration", "x"],
                  ["--require-depth-32"], ["--require-depth-cnn"]):
        with pytest.raises(SystemExit):
            _parse_args(args + flags)
    spec = gym.spec(planner_task(PRIVILEGED_BALL))
    assert spec.entry_point.endswith(":PaperPlannerEnv")
    assert spec.kwargs["env_cfg_entry_point"].endswith(":PaperPlannerEnvCfg")
    assert gym.spec(planner_task(RELATIVE_DEPTH)).entry_point.endswith(":RelativePlannerEnv")
    assert PaperPlannerEnvCfg().planner_reward == "paper"
    with pytest.raises(ValueError, match="requires"):
        PaperPlannerEnv(PaperPlannerEnvCfg(vision_mode=RELATIVE_DEPTH))


def test_every_control_has_a_fresh_global_sample(monkeypatch):
    captures = []
    monkeypatch.setattr(PlannerEnv, "_run_control", lambda self, acquire: captures.append(acquire))
    for acquire in (False, False, True):
        PaperPlannerEnv._run_control(object.__new__(PaperPlannerEnv), acquire)
    assert captures == [True, True, True]


@pytest.mark.parametrize("skill", [1, 2, 3])
def test_same_curve_independent_gap_latches_once(skill):
    env = object.__new__(PaperPlannerEnv)
    env.scene = SimpleNamespace(num_envs=3)
    env.sim = SimpleNamespace(device="cpu")
    env.catching, env.gap_conditioned = False, True
    core = env.core = PreparedGripEnv(3, device="cpu", imitation_mode=VIDEO_V1,
                                      randomize=False, physics=_GripPhysics(3, device="cpu"))
    core.reset(seed=31)
    core.skill_ids.zero_()
    env._coefficients = torch.zeros(3, 12)
    env._command_gap = torch.full((3,), .22)
    cmd = torch.zeros(3, 14)
    cmd[:, 0] = skill
    cmd[:, 13] = torch.tensor([-1., 0., 1.])
    eligible, committed = env._submit(cmd)
    assert (eligible & committed).all()
    torch.testing.assert_close(core._points, core._points[:1].expand_as(core._points))
    expected = torch.tensor([.2, .25, .3])
    torch.testing.assert_close(core._observation()[:, -2], expected)
    start = core._start.clone()
    assert torch.equal(start, core._frame + GRIP.preparation_steps)
    cmd[:, 13].neg_()
    core._frame += 3
    assert not env._submit(cmd)[1].any()
    torch.testing.assert_close(core._start, start)
    torch.testing.assert_close(core._gap_command, expected)


def test_ppo_resume_and_isolation(tmp_path):
    env = FakePlannerEnv(tmp_path)
    env.cfg = PaperPlannerEnvCfg()
    env.cfg.seed = 31
    env.catching, env.gap_conditioned = False, True
    env._camera = env._track = None
    identity = _environment_identity(env)
    assert identity["simulation_only"] and identity["ball_history_hz"] == 30
    assert identity["calibration_sha256"] is None and "predictor_sha256" not in identity
    policy = make_env_policy(env, SKILLS["all"])
    obs = torch.zeros(4, 205)
    obs[:, [INTERCEPT_VALID, LAST_SKILL]] = 1
    obs[1, INTERCEPT_VALID] = 0
    obs[2:, LAST_SKILL] = 0
    assert policy._available_skills(obs)[:, 1:].all(-1).tolist() == [True, False, False, False]
    args = SimpleNamespace(skills="all", resume=None, seed=31, updates=1, rollout_steps=4, out_dir=tmp_path/"paper")
    checkpoint = args.out_dir/"latest.pt"
    for update in (1, 2):
        train(env, SimpleNamespace(is_running=lambda: True), args, ["planner.py", "train"])
        saved = _load_checkpoint(checkpoint)
        assert saved["updates"] == update and saved["ppo_samples"] == update * 8
        verify = saved["last_metric"]["first_update_verification"]
        assert verify["low_level_frozen_and_unchanged"] and verify["finite_high_level_gradients"]
        assert verify["gap_mean_head_updated"] and verify["gap_log_std_updated"]
        assert not (args.out_dir/"predictor.pt").exists()
        args.resume = checkpoint
    with pytest.raises(ValueError, match="vision_mode"):
        launch_reward(None, checkpoint)
    with pytest.raises(ValueError, match="simulation-only"):
        pack(checkpoint, tmp_path/"unsafe.zip")
    assert not (tmp_path/"unsafe.zip").exists()
    saved["identity"]["ball_history_hz"] = 10
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match="ball_history_hz"):
        _load_checkpoint(checkpoint)
