"""Decision mask, supervision and information boundaries for online distillation."""

from types import SimpleNamespace

import pytest
import torch

from shoumen.learning.intercept_policy import InterceptPolicy
from shoumen.learning.intercept_student import (
    PairedCapture, distill_loss, distill_rollout, make_student, student_checkpoint,
)
from shoumen.learning.planner import INTERCEPT_VALID, LAST_SKILL


class _RelativeEnv:
    def _init_sim(self):
        self.num_envs = 2
        self._ball_history = torch.zeros(2, 6, 3)
        self._visible_history = torch.zeros(2, 6, dtype=torch.bool)
        self.xyz = torch.ones(2, 3)
        self.core = SimpleNamespace(_start=torch.tensor([6, 99]))

    def _reset_idx(self, env_ids):
        self.xyz[env_ids] = 1

    def _ball_in_g(self):
        return self.xyz

    def _run_control(self, acquire):
        self.xyz += 1

    def _submit(self, action):
        assert action.shape == (2, 14)
        eligible = torch.tensor([True, False])
        return eligible, eligible & (action[:, 0] != 0)


class _Paired(PairedCapture, _RelativeEnv):
    pass


def test_supervision_tracks_every_control_and_only_resets_its_lane():
    env = _Paired()
    env._init_sim()
    env._reset_idx(torch.arange(2))
    for _ in range(2):
        for acquire in (False, False, True):
            env._run_control(acquire)
    assert env._teacher_valid.all()
    assert not env._ball_history.any() and not env._visible_history.any()
    env._reset_idx(torch.tensor([0]))
    assert env._teacher_valid[0].tolist() == [False] * 5 + [True]
    assert env._teacher_xyz[0, :, 0].tolist() == [0] * 5 + [1]
    assert env._teacher_xyz[1, :, 0].tolist() == [2, 3, 4, 5, 6, 7]
    action = torch.zeros(2, 15)
    action[:, 0] = 1
    action[:, -1] = 2
    env._submit(action)
    assert env.core._start.tolist() == [8, 99]
    action[:, 0] = 0
    env._submit(action)
    assert env.core._start.tolist() == [8, 99]
    action[1, -1] = 1.5
    with pytest.raises(RuntimeError, match="control delay"):
        env._submit(action)


def test_joint_kl_weights_branch_by_teacher_skill_probability():
    teacher = InterceptPolicy().requires_grad_(False)
    student = make_student("cpu")
    with torch.no_grad():
        for model in (teacher, student):
            for p in model.parameters():
                p.zero_()
        student.mean.bias[0] = 1.
    # Teacher P(sidestep) = 1/4. Unit-variance Gaussian KL for delta=1 is 1/2.
    loss = distill_loss(student, teacher, torch.zeros(4, 205), torch.zeros(4, 214))
    torch.testing.assert_close(loss, torch.tensor(.125))
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert student.mean.bias.grad[0] == .25 and not student.mean.bias.grad[1:].any()


def test_only_student_acts_and_only_eligible_decisions_update():
    torch.manual_seed(318)
    student, teacher = make_student("cpu"), InterceptPolicy().eval().requires_grad_(False)
    optimizer = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=3e-4)
    obs, truth = torch.randn(4, 205), torch.randn(4, 214)
    obs[:, [INTERCEPT_VALID, LAST_SKILL]] = 1
    truth[:, [INTERCEPT_VALID, LAST_SKILL]] = 1
    obs[1, INTERCEPT_VALID] = obs[2, LAST_SKILL] = 0
    invalid = torch.tensor([False, False, False, True])
    expected = student.act_with_latent(obs, torch.Generator().manual_seed(77))[0]

    def step(action):
        torch.testing.assert_close(action, expected)
        assert not action[1:3].any()
        return {"policy": obs}, None, None, None, {"invalid_transition": invalid}

    env = SimpleNamespace(teacher_observation=lambda: truth, step=step)
    teacher_before = {n: p.clone() for n, p in teacher.named_parameters()}
    before = {n: p.detach().clone() for n, p in student.named_parameters()}
    _, metrics = distill_rollout(env, student, teacher, optimizer, obs, 1, torch.Generator().manual_seed(77))
    assert metrics["decisions"] == 1 and metrics["loss"] > 0
    for name, p in student.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p.grad).all() and not torch.equal(before[name], p)
        else:
            assert p.grad is None and torch.equal(before[name], p)
    assert all(p.grad is None and torch.equal(teacher_before[n], p) for n, p in teacher.named_parameters())
    invalid.fill_(True)
    expected = student.act_with_latent(obs, torch.Generator().manual_seed(77))[0]
    _, metrics = distill_rollout(env, student, teacher, optimizer, obs, 1, torch.Generator().manual_seed(77))
    assert metrics == {"decisions": 0, "loss": None}
    saved = student_checkpoint(student, {"vision_mode": "relative-depth"}, 1)
    assert set(saved) == {"format", "identity", "updates", "actor"}
    assert saved["actor"]["actor.0.weight"].shape[1] == 205
    assert all(not k.startswith(("critic.", "prediction_head.")) for k in saved["actor"])
    with pytest.raises(ValueError, match="205D"):
        student_checkpoint(teacher, {"vision_mode": "relative-depth"}, 1)


def test_restored_student_needs_no_teacher_and_checks_sensor_identity():
    from shoumen.learning.intercept_student import restore_student

    identity = dict(vision_mode="relative-depth", obs_dim=205, action_dim=15, action_protocol="skill-curve-gap-delay",
                    predictor_sha256="gru", calibration_sha256="camera", low_level_sha256={}, residual_sha256=None)
    student = make_student("cpu")
    saved = student_checkpoint(student, identity, 2)
    restored = restore_student(saved, identity, "cpu")
    obs = torch.randn(8, 205)
    obs[:, [LAST_SKILL, INTERCEPT_VALID]] = 1
    torch.testing.assert_close(student.act(obs, deterministic=True)[0], restored.act(obs, deterministic=True)[0])
    assert not any(p.requires_grad for p in restored.parameters())
    with pytest.raises(ValueError, match="predictor_sha256"):
        restore_student(saved, identity | {"predictor_sha256": "other"}, "cpu")
    saved["actor"]["unexpected"] = torch.zeros(5)
    with pytest.raises(ValueError, match="student actor"):
        restore_student(saved, identity, "cpu")
