"""Exercise the controller used for training, evaluation and frozen Planner skills."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shoumen.assets.t1_joints import STANDING
from shoumen.learning.imitation import KEEPER_V1
from shoumen.learning.motion import STAND
from shoumen.sim.grip_v2 import PreparedGripEnv, RETURN_FLOOR, residual_scale
from shoumen.timing import CONTROL_HZ
from test_front_pair import _GripPhysics


@pytest.fixture
def task(monkeypatch):
    poses = np.zeros((4, 2, 26, 16), dtype=np.float32)
    poses[..., :12] = STANDING
    monkeypatch.setattr("shoumen.learning.keeper_motion.keeper_reference", lambda: SimpleNamespace(table=poses))
    env = PreparedGripEnv(4, randomize=False, device="cpu", physics=_GripPhysics(4, device="cpu"),
                          imitation_mode=KEEPER_V1)
    env.reset(seed=402)
    env._start.fill_(20)
    return env


def test_preview_only_after_commit_and_recovery_clock_is_observable(task):
    task._frame = task._start + torch.tensor([-11, -10, -1, 0])
    obs = task._observation()
    assert obs.shape == (4, 438)
    torch.testing.assert_close(obs[0, :15].reshape(5, 3), task._points[0, :1].expand(5, 3))
    torch.testing.assert_close(obs[1:, :15], task._points[1:].flatten(1))
    torch.testing.assert_close(obs[:, 15], torch.tensor([0., -0.4, -0.04, 0.]))
    # A Planner row can reach the final ten controls without ever committing.
    task.skill_ids[0] = STAND
    task._frame = task._start + torch.tensor([-2, 25, 50, 100])
    obs = task._observation()
    torch.testing.assert_close(obs[:, :15], task._points[:, :1].expand(-1, 5, -1).flatten(1))
    torch.testing.assert_close(obs[:, 15], torch.tensor([0., 1., 1. + 25 / 75, 2.]))


def test_residual_tapers_after_landing_without_changing_actor_samples(task):
    ages = torch.arange(-10, 501)
    scale = residual_scale(ages)
    assert torch.all(scale[ages <= 49] == 1)
    assert torch.all(scale[1:] <= scale[:-1])
    assert torch.all(scale[ages == 50] < 1)
    assert scale[ages == 74].item() == pytest.approx(.55)
    torch.testing.assert_close(scale[ages >= 99], torch.full_like(scale[ages >= 99], RETURN_FLOOR))
    task._frame = task._start + torch.tensor([24, 49, 74, 99])
    samples = torch.full((4, 12), .2)
    control = task.begin_control(samples)
    expected = task._stance + samples * task._action_scale * torch.tensor([1., 1., .55, .10])[:, None]
    torch.testing.assert_close(task._raw_target, expected)
    torch.testing.assert_close(control.target, expected)
    assert (samples == .2).all()
    window = task.physics.step(control.filtered, control.substeps)
    _, _, _, info = task.finish_control(control, window)
    torch.testing.assert_close(info["final_observation"][:, 424:436], expected)
    assert info["grip_target_still"][3] > info["grip_target_still"][0]


def test_true_joint_differences_do_not_cross_partial_resets(task):
    task._frame = task._start + 30
    samples = torch.zeros(4, 12)
    def read():
        control = task.begin_control(samples)
        window = task.physics.step(control.filtered, control.substeps)
        return task.finish_control(control, window)[-1]
    first = read()
    second = read()
    # Mock physics moves +0.1 rad from initial q in one control window and holds.
    assert CONTROL_HZ == 50
    torch.testing.assert_close(first["grip_joint_still"], torch.full((4,), 1 / (1 + (5 / 2)**2)))
    torch.testing.assert_close(second["grip_joint_still"], torch.ones(4))
    mask = torch.tensor([True, False, False, True])
    task._reset_episodes(mask)
    third = read()
    torch.testing.assert_close(third["grip_joint_still"][mask], first["grip_joint_still"][mask])
    torch.testing.assert_close(third["grip_joint_still"][~mask], second["grip_joint_still"][~mask])
    assert third["grip_target_still"].eq(1).all()


def test_original_command_set_is_reproducible_without_switching_priors(task):
    from shoumen.eval_native import set_evaluation_curves
    from shoumen.learning.imitation import VIDEO_V1
    from shoumen.learning.motion import DIVE

    prior = task._pose_table.clone()
    task.reset(seed=81)
    command = task._points.clone()
    gap = task._gap_command.clone()
    set_evaluation_curves(task, True)
    task.reset(seed=81)
    old = PreparedGripEnv(4, randomize=False, device="cpu", physics=_GripPhysics(4, device="cpu"),
                          imitation_mode=VIDEO_V1)
    old.reset(seed=81)
    torch.testing.assert_close(task._points, old._points)
    torch.testing.assert_close(task._gap_command, gap)
    torch.testing.assert_close(task._pose_table, prior)
    assert task.imitation_mode == KEEPER_V1
    assert not torch.equal(task._points[task.skill_ids == DIVE], command[task.skill_ids == DIVE])
    set_evaluation_curves(task, False)
    task.reset(seed=81)
    torch.testing.assert_close(task._points, command)
