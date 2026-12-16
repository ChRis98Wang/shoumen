"""Keeper trajectory and reward checks at the 50 Hz action clock."""

import numpy as np
import torch

from shoumen.learning.bezier import bezier
from shoumen.learning.front_pair import (
    CLOSE_STEPS, GAP_DEFAULT_M, GAP_STANDING_M, OPEN_LEAD_STEPS, SIDESTEP_AFTER_STEPS,
    decode_midpoint_curve, front_imitation_weight, front_pair_reward,
)
from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, STAND, decode_curve
from shoumen.learning.rewards import ControlRewardConfig, control_reward
from shoumen.timing import ACTION_STEPS, KEY_STEPS


def test_dive_commands_include_keeper_interception_and_keep_original_horizontal_curve():
    feet = np.array([[.17, .16, .03], [.17, -.16, .03]])
    phase = np.arange(ACTION_STEPS + 1) / ACTION_STEPS
    for sign in (-1, 1):
        heights = []
        for z in (-1, 0, 1):
            action = np.zeros((4, 3))
            action[1, 1], action[:, 2] = sign * .25, z
            side, points = decode_midpoint_curve(DIVE, action, feet)
            _, old = decode_midpoint_curve(DIVE, action, feet, imitation_mode=VIDEO_V1)
            _, scalar = decode_curve(DIVE, action.ravel(), feet, imitation_mode=KEEPER_V1)
            assert side == sign
            np.testing.assert_allclose(points, scalar)
            np.testing.assert_allclose(points[:, :2], old[:, :2])
            np.testing.assert_allclose(points[[0, -1]], old[[0, -1]])
            positions, velocity = bezier(points, phase)
            heights.append(positions[KEY_STEPS[DIVE], 2] - points[0, 2])
            if z == 0:
                assert abs(velocity[0, 2]) < 1e-7
                assert abs(positions[:, 2].argmax() - KEY_STEPS[DIVE]) <= 1
                old_height = bezier(old, phase)[0][KEY_STEPS[DIVE], 2] - old[0, 2]
                np.testing.assert_allclose(old_height, 0.20180352)
        assert heights[0] < .42 < heights[-1]
        assert abs(heights[1] - .42) < .10


def test_front_joint_weight_fades_until_open_then_returns_only_after_sidestep_pair_window():
    step = torch.arange(ACTION_STEPS + 1)
    weight = front_imitation_weight(torch.tensor([STAND, SIDESTEP, DIVE, JUMP])[:, None], step)
    assert weight[STAND].eq(1).all() and weight[:, 0].eq(1).all()
    for skill in (SIDESTEP, DIVE, JUMP):
        opened = KEY_STEPS[skill] - OPEN_LEAD_STEPS
        assert weight[skill, :opened + 1].diff().lt(0).all()
        end = KEY_STEPS[skill] + SIDESTEP_AFTER_STEPS if skill == SIDESTEP else ACTION_STEPS
        assert weight[skill, opened:end + 1].eq(0).all()
    end = KEY_STEPS[SIDESTEP] + SIDESTEP_AFTER_STEPS
    assert weight[SIDESTEP, end:end + CLOSE_STEPS + 1].diff().gt(0).all()
    assert weight[SIDESTEP, end + CLOSE_STEPS:].eq(1).all()


def test_waive_only_active_front_prior_penalty_and_keep_rear_body_and_recovery():
    q = torch.zeros(5, 12)
    q[0, :6] = q[4, :6] = 0.5
    q[1, 6:] = 0.5
    z = torch.zeros(5)
    xyz = torch.zeros(5, 3)
    args = dict(
        toe_position=xyz, desired_toe_position=xyz, toe_velocity=xyz, desired_toe_velocity=xyz,
        joint_position=q, reference_joint_position=torch.zeros_like(q),
        base_height=torch.tensor([0., 0., .1, 0., 0.]), reference_base_height=z,
        base_orientation_rpy=xyz, reference_base_orientation_rpy=xyz,
        base_angular_velocity=xyz, base_angular_acceleration=xyz, joint_torque=torch.zeros_like(q),
        skill_active=torch.tensor([True, True, True, True, False]),
    )
    keeper = ControlRewardConfig(imitation_mode=KEEPER_V1)
    full = control_reward(**args, cfg=keeper)
    faded = control_reward(**args, cfg=keeper, front_imitation_weight=z)
    old = control_reward(**args, cfg=ControlRewardConfig(imitation_mode=VIDEO_V1), front_imitation_weight=z)
    assert faded.imitation[0] == faded.imitation[3] == 1.
    assert full.imitation[0] < 1 and faded.imitation[[1, 2, 4]].lt(1).all()
    torch.testing.assert_close(faded.imitation[1:], full.imitation[1:])
    torch.testing.assert_close(old.imitation, full.imitation)


def test_pair_shaping_from_misaligned_to_captured_foot_positions_is_symmetric():
    # Approach a commanded pair from an offset and over-wide sidestep.
    delta = torch.tensor([[.26, .46, 0], [.20, .4, 0], [.08, .32, 0], [0., GAP_DEFAULT_M, 0.],
                          [0., -.25, 0], [0., -.10, 0]])
    feet = torch.stack((delta, -delta), dim=1) / 2
    zeros = torch.zeros(len(feet))
    active = torch.ones_like(zeros, dtype=torch.bool)
    args = dict(skill_ids=torch.full((len(feet),), SIDESTEP),
                phase=zeros + KEY_STEPS[SIDESTEP] / ACTION_STEPS,
                command_gap_m=zeros + GAP_DEFAULT_M, initial_gap_m=zeros + GAP_STANDING_M,
                heading_rad=zeros, tracking_error_m=zeros, active=active, valid=active)
    old = front_pair_reward(**args, toe_xyz_m=feet, imitation_mode=VIDEO_V1)
    new = front_pair_reward(**args, toe_xyz_m=feet, imitation_mode=KEEPER_V1)
    mirrored = feet.flip(1) * torch.tensor([1., -1., 1.])
    torch.testing.assert_close(new.total, front_pair_reward(**args, toe_xyz_m=mirrored).total)
    assert new.total[:4].diff().gt(0).all() and new.total[0] > 10 * old.total[0]
    assert new.total[4] < new.total[5] < 0 and old.total[4:].eq(0).all()
    wrong = front_pair_reward(**(args | {"command_gap_m": zeros + .30}), toe_xyz_m=feet)
    assert wrong.total[3] < new.total[3]
    for field in ("target_m", "actual_m", "error_m", "signed_lateral_m", "misalignment_m"):
        torch.testing.assert_close(getattr(old, field), getattr(new, field))
