"""Check metric curve commands, mirroring, and the T1 imitation keyframes."""

import json

import numpy as np

from shoumen.learning.motion import (
    DIVE, JUMP, LEG_POSITION_LIMITS, LEG_VELOCITY_LIMIT, MOTION_DURATION,
    SIDESTEP, SKILL_NAMES, STAND, bezier, decode_curve, reference,
)


def main():
    stand_q = np.array((0.0, 0.58, -1.25) * 2 + (0.0, 0.84, -1.66) * 2)
    stand_height = 0.391
    stand_rpy = np.zeros(3)
    nominal_feet = np.array([[0.1705, 0.16615, 0.0314], [0.1705, -0.16615, 0.0314]])
    origin = np.array([0.20, 0, 0])
    action = np.linspace(-0.8, 0.9, 12)
    action[4] = 0.25
    mirror_action = (action.reshape(4, 3) * [1, -1, 1]).ravel()
    no_action = np.zeros(12)
    phase = np.linspace(0, 1, 1001)
    dt = MOTION_DURATION / (len(phase) - 1)
    min_q, max_q = LEG_POSITION_LIMITS.T
    results = {}

    side, still_curve = decode_curve(STAND, no_action, nominal_feet)
    assert side == 0
    np.testing.assert_allclose(still_curve, np.tile(nominal_feet.mean(axis=0), (5, 1)))
    np.testing.assert_array_equal(reference(STAND, 0, 0.5, stand_q, stand_height, stand_rpy)[0], stand_q)

    for skill in (SIDESTEP, DIVE, JUMP):
        left, left_points = decode_curve(skill, action, nominal_feet)
        right, right_points = decode_curve(skill, mirror_action, nominal_feet)
        assert (left, right) == (1, -1)
        np.testing.assert_allclose(right_points, left_points * [1, -1, 1])
        np.testing.assert_allclose(decode_curve(skill, action, nominal_feet, origin)[1], left_points + origin)
        expected_anchor = nominal_feet[0] if skill == SIDESTEP else nominal_feet.mean(axis=0)
        np.testing.assert_allclose(left_points[0], expected_anchor)
        _, controls = decode_curve(skill, no_action, nominal_feet)
        position, velocity = bezier(controls, phase)
        np.testing.assert_allclose(position[[0, -1]], controls[[0, -1]])
        np.testing.assert_allclose(velocity[[0, -1]], 4 * np.diff(controls, axis=0)[[0, -1]] / MOTION_DURATION)
        derivative_error = np.abs((position[2:] - position[:-2]) / (2 * dt) - velocity[1:-1]).max()
        assert derivative_error < 5.0e-5

        left_frames = [reference(skill, left, t, stand_q, stand_height, stand_rpy) for t in phase]
        right_frames = [reference(skill, right, t, stand_q, stand_height, stand_rpy) for t in phase]
        left_q = np.stack([frame[0] for frame in left_frames])
        left_h = np.stack([frame[1] for frame in left_frames])
        left_rpy = np.stack([frame[2] for frame in left_frames])
        right_q = np.stack([frame[0] for frame in right_frames])
        right_h = np.stack([frame[1] for frame in right_frames])
        right_rpy = np.stack([frame[2] for frame in right_frames])
        mirrored_q = (left_q.reshape(-1, 4, 3)[:, [1, 0, 3, 2]] * [-1, 1, 1]).reshape(-1, 12)
        np.testing.assert_allclose(right_q, mirrored_q)
        np.testing.assert_allclose(right_h, left_h)
        np.testing.assert_allclose(right_rpy, left_rpy * [-1, 1, -1])
        np.testing.assert_array_equal(left_q[[0, -1]], [stand_q, stand_q])
        np.testing.assert_array_equal(left_h[[0, -1]], [stand_height, stand_height])
        np.testing.assert_array_equal(left_rpy[[0, -1]], [stand_rpy, stand_rpy])
        assert np.all((min_q <= left_q) & (left_q <= max_q))
        assert np.all((min_q <= right_q) & (right_q <= max_q))
        peak_joint_speed = float(np.max(np.abs(np.diff(left_q, axis=0))) / dt)
        assert 0 < peak_joint_speed < LEG_VELOCITY_LIMIT
        results[SKILL_NAMES[skill]] = {
            "anchor_left_m": expected_anchor.tolist(),
            "time_derivative_error_m_s": float(derivative_error),
            "nominal_curve_lateral_range_m": float(np.ptp(position[:, 1])),
            "nominal_curve_peak_z_m": float(position[:, 2].max()),
            "reference_peak_joint_speed_rad_s": peak_joint_speed,
            "reference_min_base_height_m": float(left_h.min()),
            "reference_max_base_height_m": float(left_h.max()),
        }
    assert results["dive"]["nominal_curve_lateral_range_m"] > results["sidestep"]["nominal_curve_lateral_range_m"]
    assert results["jump"]["nominal_curve_peak_z_m"] > results["dive"]["nominal_curve_peak_z_m"]
    print(json.dumps({"motion_duration_s": MOTION_DURATION, "skills": results}, sort_keys=True))


if __name__ == "__main__":
    main()
