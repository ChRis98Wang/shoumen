"""Native-tick Keeper reward checks without an Isaac Sim launch."""

import json
from types import SimpleNamespace

import pytest
import torch

from shoumen.learning.keeper_save import CONTACT_MS, SAVE, SAVE_MODES, KeeperSaveReward, save_identity
from shoumen.learning.keeper_save_env import SaveRewardMixin
from shoumen.learning.shot_reward import CATCH
from shoumen.soccer.shooting import BALL, GOAL_WIDTH
from shoumen.timing import PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL


def window(n=1, start=0, *, touch=0, front=0):
    k = PHYSICS_STEPS_PER_CONTROL
    target = torch.tensor([.5, .1, .2]).expand(n, -1)
    ball = target.repeat(k + 1, 1, 1)
    feet = ball[..., None, :] + torch.tensor([[0., .11, 0.], [0., -.11, 0.]])
    def flag(value):
        return torch.full((n,), value)
    return dict(
        ball=ball, velocity=torch.zeros_like(ball), target=target, feet=feet, heading=torch.zeros(k, n),
        front_contact=torch.zeros(k, n, dtype=torch.bool), bilateral=torch.zeros(k, n, dtype=torch.long),
        tick=flag(start + k), touch_tick=flag(touch), front_tick=flag(front)[:, None].repeat(1, 2),
        active=flag(True), committed=flag(True), valid=flag(True), scored=flag(False), fell=flag(False),
    )


def test_measured_arrival_uses_first_cross_or_touch_and_current_midpoint():
    reward = KeeperSaveReward(6, "cpu", "timing")
    pre = window(6)
    pre["ball"][:, :, 0] = .62
    pre["feet"][:, 1, :, 0] += .2
    assert not reward.step(**pre).any()
    data = window(6, 10)
    data["touch_tick"][2] = 11
    data["ball"][0, :, 0] = .51
    data["ball"][:, 2, 0] = .56  # Deflected before command X.
    data["ball"][:, 3, 1] += .19
    data["feet"][:, 4, :, 2] += .19
    data["active"][5] = False
    timing, clearance, capture = reward.step(**data).T
    assert timing[0] == pytest.approx(.50)  # Arrival at 2 ms, ball at 22 ms.
    assert 0 < timing[2] < timing[1] < timing[0]
    assert not timing[3:].any() and not clearance.any() and not capture.any()
    assert not reward.step(**data).any()
    reward.reset([1])
    assert reward.step(**data)[:, 0].tolist() == pytest.approx([0., timing[1].item(), 0., 0., 0., 0.])


def test_clearance_is_sampled_once_150ms_after_first_force_and_revoked_on_failure():
    reward = KeeperSaveReward(7, "cpu", "clearance")
    first = window(7, touch=4, front=4)
    first["velocity"][3, :, 0] = -6.
    first["committed"][4] = False
    first["velocity"][3, 5, 0] = 1.
    change = reward.step(**first)[:, 1]
    assert CATCH.front_gain + change[0] == pytest.approx(.30)
    assert change[4] == 0.
    # 4 + 75 = tick 79. Samples on either side have different velocities.
    assert not reward.step(**window(7, 60, touch=4, front=4)).any()
    delayed = window(7, 70, touch=4, front=4)
    delayed["velocity"][9, :, 0] = torch.tensor([-3., 2., 5., 0., 1., 1., -9.])
    delayed["ball"][9, 2, 0] = 1.1
    delayed["ball"][9, 3, 1] = -SAVE.safe_y_m - .05
    delayed["velocity"][9, 3, 1] = -2.
    sample = reward.step(**delayed)[:, 1]
    assert sample.tolist() == pytest.approx([.25, 1.5, 3., 2., 0., 0., 0.])
    assert not reward.step(**window(7, 80, touch=4, front=4)).any()
    ending = window(7, 100, touch=4, front=4)
    ending["scored"][:3] = True
    ending["fell"][2:4] = True
    adjusted = reward.step(**ending)[:, 1]
    assert (adjusted + sample).tolist() == pytest.approx([-1.5, -1.5, 0., 0., 0., 0., 0.])


def test_side_escape_requires_whole_ball_outside_the_wider_goal():
    assert SAVE.safe_y_m == pytest.approx(GOAL_WIDTH / 2 + BALL.radius)
    reward = KeeperSaveReward(4, "cpu", "clearance")
    contact = window(4, touch=4)
    contact["velocity"][3, :, 0] = -6.
    reward.step(**contact)
    delayed = window(4, 70, touch=4)
    # At +/-0.90 m the ball still overlaps the opening, even if moving outward.
    sign = torch.tensor([1., -1., 1., -1.])
    delayed["ball"][9, :, 1] = sign * torch.tensor([.90, .90, 1.01, 1.01])
    delayed["velocity"][9, :, 1] = 2. * sign
    assert reward.step(**delayed)[:, 1].tolist() == pytest.approx([.5, .5, 2., 2.])


def test_native_capture_requires_current_force_geometry_and_braking_together():
    reward = KeeperSaveReward(6, "cpu", "capture")
    data = window(6, touch=1, front=1)
    data["velocity"][0, :, 0] = -6.
    data["bilateral"][:2] = torch.tensor([1, 2])[:, None]
    data["front_contact"][:2] = True
    data["velocity"][1:3, 1, 0] = 5.  # Slow only after both contacts ended.
    data["feet"][:, 2] = data["feet"][:, 2].flip(1)
    data["bilateral"][:, 3] = 0
    data["bilateral"][1, 4] = 0  # Single native tick, not 4 ms.
    data["front_contact"][:, 5] = False
    score = reward.step(**data)[:, 2]
    assert score[0] == pytest.approx(1.15)
    assert score[0] > score[4] > score[1] > score[3] > 0
    assert score[2] == score[5] == 0.
    assert not reward.step(**window(6, 10, touch=1, front=1)).any()
    assert not reward.step(**data).any()  # No double payment on a repeated peak.


def test_capture_progress_and_hold_thresholds_are_independent():
    reward = KeeperSaveReward(1, "cpu", "capture")
    samples = []
    for i, ms in enumerate(CONTACT_MS):
        reward.set_progress(i * SAVE.stage_controls)
        assert reward.contact_ms == ms
        reward.reset([0])
        data = window(touch=1, front=1)
        data["velocity"][0, :, 0] = -6.
        data["front_contact"][:2] = True
        data["bilateral"][:2, 0] = torch.tensor([1, 2])
        samples.append(reward.step(**data)[0, 2])
    assert all(a > b for a, b in zip(samples, samples[1:]))
    reward.set_progress(10**9)
    assert reward.contact_ms == 100 and PHYSICS_HZ == 500


@pytest.mark.parametrize("mode", SAVE_MODES)
def test_reward_identity_and_invalid_or_post_goal_contacts(mode):
    identity = save_identity(mode)
    assert identity["mode"] == mode and len(identity["sha256"]) == 64
    assert json.loads(json.dumps(identity)) == identity
    reward = KeeperSaveReward(4, "cpu", mode)
    data = window(4, touch=1, front=1)
    data["velocity"][0, :, 0] = -6.
    data["bilateral"][0] = 1
    data["front_contact"][0] = True
    for index, key in enumerate(("scored", "fell", "valid", "committed")):
        data[key][index] = index < 2
    assert not (reward.step(**data) > 0).any()
    assert not reward.step(**window(4, 70, touch=1, front=1)).any()
    assert save_identity(None) is None
    with pytest.raises(ValueError):
        save_identity("other")


class Pitch:
    """A 4 ms double contact occurs and ends between two 50 Hz observations."""

    def __init__(self):
        self.num_envs, self.device = 1, "cpu"
        self._launch_ticks = torch.zeros(1, dtype=torch.long)
        self.robot_touch_tick = self._launch_ticks.clone()
        self.front_ball_touch_tick = torch.zeros(1, 2, dtype=torch.long)
        self.front_ball_contact = self.front_ball_touch_tick.bool()
        self.bilateral_contact_ticks = self._launch_ticks.clone()
        self.scored = self._launch_ticks.bool()
        self._active_ball = ~self.scored
        self._previous_ball = torch.tensor([[.5, .1, .2]])
        self.ball_velocity = torch.tensor([[-6., 0., 0.]])
        self.scene = SimpleNamespace(env_origins=torch.tensor([[3., 4., 5.]]))
        poses = torch.zeros(1, 2, 7)
        poses[..., :3] = self._previous_ball + self.scene.env_origins
        data = SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=poses),
                               root_link_pose_w=SimpleNamespace(torch=poses[:, 0]))
        self.body = SimpleNamespace(robot=SimpleNamespace(data=data), _toe_ids=[0, 1],
                                    _toe_centers=torch.tensor([[0., .11, 0.], [0., -.11, 0.]]),
                                    _quat_apply=lambda q, v: v, _euler=lambda q: (None, None, q[:, 0]),
                                    axes=torch.eye(3)[None], origin=self.scene.env_origins)
        self.core = SimpleNamespace(skill_ids=torch.tensor([2]), _frame=torch.tensor([1]), _start=torch.tensor([0]),
                                    _points=self._previous_ball[:, None].repeat(1, 5, 1),
                                    _weights=torch.full((26, 2, 5), .2))

    def _record_pitch_tick(self):
        self._launch_ticks += 1
        tick = self._launch_ticks.item()
        if tick == 1:
            self.robot_touch_tick[:] = self.front_ball_touch_tick[:] = tick
            self.ball_velocity = torch.zeros_like(self.ball_velocity)
        self.front_ball_contact[:] = tick <= 2
        self.bilateral_contact_ticks[:] = tick if tick <= 2 else 0

    def _run_control(self, acquire):
        for _ in range(PHYSICS_STEPS_PER_CONTROL):
            self._record_pitch_tick()
        return torch.zeros(1), self.scored, self.scored, self.scored

    def step(self, action):
        reward, _, _, _ = self._run_control(True)
        info = dict(invalid_transition=self.scored, metrics={}, max_bilateral_contact_ticks=torch.tensor([2]))
        return {}, reward, self.scored, ~self.scored, info


class TrainingPitch(SaveRewardMixin, Pitch):
    pass


def test_mixin_preserves_baseline_and_captures_interior_ticks_for_all_modes():
    assert not TrainingPitch().step(None)[1].any()
    values = {}
    for mode in SAVE_MODES:
        env = TrainingPitch()
        env.enable_save_reward(mode)
        env.set_save_progress(0)
        _, reward, _, _, info = env.step(None)
        metrics = info["metrics"]
        assert metrics["finished_bilateral_4ms"] == 1 and metrics["finished_bilateral_10ms"] == 0
        assert reward.item() == pytest.approx(metrics["save_reward_sum"].item())
        values[mode] = reward.item()
        assert not env.step(None)[1].any()
    assert values["capture"] == pytest.approx(1.15)
    assert values["clearance"] == pytest.approx(-.25)
    assert 0 < values["timing"] < .50
    assert values["timing-clearance"] == pytest.approx(values["timing"] + values["clearance"])
    assert values["combined"] == pytest.approx(values["timing-clearance"] + values["capture"])
