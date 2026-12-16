"""Exercise the keeper prior through Grip's actual control and scoring path."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shoumen.assets.t1_body import STANDING
from shoumen.learning.bezier_reward import ACTION_STEPS, KEY_STEPS
from shoumen.learning.front_pair import GAP_MAX_M, GAP_MIN_M
from shoumen.learning.grip_v2 import GRIP, GripRewardV2, score_window
from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1
from shoumen.learning.motion import DIVE, JUMP, STAND
from shoumen.sim.grip_task import T1GripGPUEnv
from shoumen.sim.grip_v2 import PreparedGripEnv
from shoumen.sim.keeper_grip import make_grip_env
from test_front_pair import _GripPhysics


@pytest.fixture
def poses(monkeypatch):
    # Distinct per skill, side and window so a phase or mirror mix-up is visible.
    table = np.zeros((4, 2, ACTION_STEPS + 1, 16))
    table[..., :12] = STANDING
    signed = np.arange(1, 4)[:, None, None] * np.array([1, -1])[:, None] * np.arange(ACTION_STEPS + 1)
    table[1:, ..., 0] = signed * 0.005
    table[1:, ..., 12:15] = signed[..., None] * [0.001, 0.006, -0.009]
    table.setflags(write=False)
    monkeypatch.setattr("shoumen.learning.keeper_motion.keeper_reference", lambda: SimpleNamespace(table=table))
    return torch.tensor(table, dtype=torch.float32)


def _make(mode, *, prepared=True):
    return make_grip_env(
        4, prepared=prepared, imitation_mode=mode, device="cpu", randomize=False,
        physics=_GripPhysics(4, device="cpu"),
    )


def test_keeper_changes_only_dive_height_without_loading_video(poses, monkeypatch):
    with pytest.raises(ValueError, match="prepared 50 Hz"):
        _make(KEEPER_V1, prepared=False)
    assert type(_make(VIDEO_V1, prepared=False)) is T1GripGPUEnv
    old = _make(VIDEO_V1)

    def fail_builtin(*_):
        pytest.fail("Keeper must use its own reference from initialization")

    monkeypatch.setattr("shoumen.sim.low_level._builtin_reference", fail_builtin)
    env = _make(KEEPER_V1)
    assert env._reward_cfg.imitation_mode == KEEPER_V1
    assert env._recovery_quality is None
    assert type(env) is type(old) is PreparedGripEnv
    assert env.imitation_mode == KEEPER_V1 and old.imitation_mode == VIDEO_V1
    assert not torch.equal(old._pose_table, env._pose_table)
    torch.testing.assert_close(env._pose_table, poses)
    assert not env._pose_table.requires_grad
    torch.testing.assert_close(env.reset(seed=31), old.reset(seed=31))
    torch.testing.assert_close(env._action_scale, old._action_scale)
    dive = env.skill_ids == DIVE
    torch.testing.assert_close(env._points[~dive], old._points[~dive])
    torch.testing.assert_close(env._points[dive, :, :2], old._points[dive, :, :2])
    torch.testing.assert_close(env._points[dive][:, [0, -1]], old._points[dive][:, [0, -1]])
    assert not torch.equal(env._points[dive, 1:-1, 2], old._points[dive, 1:-1, 2])
    env._gap_command[:] = torch.tensor([GAP_MIN_M, GAP_MAX_M] * 2)
    obs = env._observation()
    assert obs.shape == (4, 438)
    torch.testing.assert_close(obs[:, -2], env._gap_command)
    actions = torch.linspace(-1, 1, 48).reshape(4, 12)
    env._frame, old._frame = env._start.clone(), old._start.clone()
    torch.testing.assert_close(env.begin_control(actions).target, old.begin_control(actions).target)


@pytest.mark.parametrize("side", [1, -1])
def test_keeper_active_frames_and_standing_boundaries(side, poses):
    env = _make(KEEPER_V1)
    env.reset(seed=31, side=side)
    env._frame = env._start - 1
    rewarder = GripRewardV2(4, "cpu")
    for age in range(ACTION_STEPS + 2):
        active = 1 <= age <= ACTION_STEPS
        ref = poses[env.skill_ids if active else STAND, int(side < 0), min(age, ACTION_STEPS)]
        ref = ref.expand(4, -1)
        control = env.begin_control(torch.zeros(4, 12, requires_grad=True))
        window = env.physics.step(control.filtered, control.substeps)
        # At interception the front legs can deviate from the recorded pose to
        # serve the command. The other joints and body must still match the prior.
        q = ref[:, :12].clone()
        at_key = torch.tensor(KEY_STEPS)[env.skill_ids] == age
        q[at_key, :6] += .2
        base = env._initial.base_pose.clone()
        base[:, 2] += ref[:, 12]
        center = torch.bmm(env._weights[min(age, ACTION_STEPS), :1].expand(4, -1, -1), env._points)
        feet = env.physics.feet
        if active:
            feet = feet - feet.mean(1, keepdim=True) + center
        feedback = window.feedback._replace(
            q=q, rpy=env._initial.rpy + ref[:, 13:], base_pose=base,
            toe_positions=feet @ env.physics.axes.transpose(1, 2) + env.physics.origin[:, None],
        )
        window = window._replace(feedback=feedback, collision=torch.zeros(4, dtype=torch.bool))
        _, terminated, truncated, info = env.finish_control(control, window)
        assert not (terminated | truncated).any()
        assert info["grip_age"].eq(age).all()
        torch.testing.assert_close(info["imitation"], torch.ones(4))
        reward, terms = score_window(rewarder, info, env.skill_ids, terminated, truncated, info["simulation_invalid"])
        assert not reward.requires_grad and reward.isfinite().all()
        if KEY_STEPS[JUMP] < age <= ACTION_STEPS:
            jumping = env.skill_ids == JUMP
            assert terms["grip_air_bonus"][jumping].gt(0.99 * GRIP.jump_return_gain).all()
