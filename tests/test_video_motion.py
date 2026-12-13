import numpy as np
import pytest

from shoumen.learning.bezier import MOTION_DURATION
from shoumen.learning.bezier_metrics import summarize_bezier_attainment
from shoumen.learning.motion import DIVE, JUMP, LEG_POSITION_LIMITS, LEG_VELOCITY_LIMIT, SIDESTEP, SKILL_NAMES, STAND
from shoumen.learning.video_motion import KEYFRAMES, sample
from shoumen.sim.low_level import ACTIVE_STEPS


STANCE = np.array((0., .58, -1.25) * 2 + (0., .84, -1.66) * 2)
BASE_HEIGHT = .395
RPY = np.array((.015, -.01, .1))


def test_bezier_attainment_windows_match_reference_and_controller():
    attainment = summarize_bezier_attainment({"imitation_mode": "video_v1", "skills": {}})
    assert attainment["skill_steps"] == ACTIVE_STEPS == 15
    for skill in (SIDESTEP, DIVE, JUMP):
        window = attainment["interception_windows"][SKILL_NAMES[skill]]
        event, = [key for key in KEYFRAMES[skill] if key.event == window["event"]]
        assert window["event_phase"] == event.phase
        assert window["window_end_phase"] == window["step"] / ACTIVE_STEPS
        assert window["step"] == min(range(1, ACTIVE_STEPS + 1), key=lambda step: abs(event.phase - step / ACTIVE_STEPS))


@pytest.mark.parametrize("skill", [SIDESTEP, DIVE, JUMP])
def test_clip_applies_source_keys_relative_to_stance(skill):
    for key in KEYFRAMES[skill]:
        pose = sample(skill, 1, key.phase, STANCE, BASE_HEIGHT, RPY)
        assert pose.joint_position == pytest.approx(key.joint_angles)
        assert pose.base_height == pytest.approx(BASE_HEIGHT + key.base_xyz_offset[2])
        assert pose.base_rpy == pytest.approx(RPY + key.base_rpy_offset)
        assert pose.base_xy_offset == pytest.approx(key.base_xyz_offset[:2])
        assert (key.source_frame is None) == (key.source_ms is None)
    standing = sample(STAND, 0, .75, STANCE, BASE_HEIGHT, RPY)
    for phase in (-.1, 1.1):
        pose = sample(skill, -1, phase, STANCE, BASE_HEIGHT, RPY)
        assert list(pose.joint_position) == list(standing.joint_position)
        assert pose.base_height == standing.base_height
        assert list(pose.base_rpy) == list(standing.base_rpy)
    assert sample(skill, 1, 1, STANCE, BASE_HEIGHT, RPY).base_xy_offset[1] > .2


@pytest.mark.parametrize("skill", [SIDESTEP, DIVE, JUMP])
def test_mirrored_reference_respects_t1_position_and_velocity_limits(skill):
    phases = np.linspace(0, 1, 201)
    left = [sample(skill, 1, phase, STANCE, BASE_HEIGHT, RPY) for phase in phases]
    right = [sample(skill, -1, phase, STANCE, BASE_HEIGHT, RPY) for phase in phases]
    for original, reflected in zip(left, right, strict=True):
        swapped = (original.joint_position - STANCE).reshape(4, 3)[[1, 0, 3, 2]]
        assert reflected.joint_position == pytest.approx(STANCE + (swapped * (-1, 1, 1)).ravel())
        assert reflected.base_height == original.base_height
        assert reflected.base_rpy - RPY == pytest.approx((original.base_rpy - RPY) * (-1, 1, -1))
        assert reflected.base_xy_offset == pytest.approx(original.base_xy_offset * (1, -1))
    for poses in (left, right):
        joints = np.asarray([pose.joint_position for pose in poses])
        assert np.all(joints >= LEG_POSITION_LIMITS[:, 0])
        assert np.all(joints <= LEG_POSITION_LIMITS[:, 1])
        time_step = MOTION_DURATION * (phases[1] - phases[0])
        assert np.max(np.abs(np.diff(joints, axis=0)) / time_step) < LEG_VELOCITY_LIMIT


def test_skill_landmarks_distinguish_single_toe_block_and_both_front_legs():
    side = sample(SIDESTEP, 1, .32, STANCE, BASE_HEIGHT, RPY)
    dive_load = sample(DIVE, 1, .32, STANCE, BASE_HEIGHT, RPY)
    dive_block = sample(DIVE, 1, .63, STANCE, BASE_HEIGHT, RPY)
    jump_block = sample(JUMP, 1, .49, STANCE, BASE_HEIGHT, RPY)
    assert np.linalg.norm(side.joint_position[:3] - STANCE[:3]) > .45
    assert np.linalg.norm(side.joint_position[3:6] - STANCE[3:6]) < .1
    assert dive_load.base_rpy[1] < -.65
    assert dive_block.base_rpy[1] > dive_load.base_rpy[1] + .5
    assert dive_block.base_rpy[2] > 1.1
    assert jump_block.base_rpy[1] < -.95
    for block in (dive_block, jump_block):
        front_change = (block.joint_position - STANCE)[:6].reshape(2, 3)
        assert np.all(np.linalg.norm(front_change, axis=1) > .4)
