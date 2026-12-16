"""T1 engineering reference motions and metric fourth-order Bézier commands."""

from __future__ import annotations

import numpy as np

from shoumen.learning.bezier import MOTION_DURATION, bezier
from shoumen.learning.imitation import KEEPER_V1, LEGACY, VIDEO_V1, validate_imitation_mode


STAND = 0
SIDESTEP = 1
DIVE = 2
JUMP = 3
SKILL_NAMES = ("stand", "sidestep", "dive", "jump")

# Primebot T1-V2.urdf at 3a3a8b1bb31233f9add4362ccb9389821e85d86c.
# Joints are grouped as FL, FR, RL, RR, each in hip roll, hip pitch, knee order.
LEG_POSITION_LIMITS = np.array([
    [(-0.43633, 0.43633), (-1.1868, 4.3284), (-2.5831, 2.5831)],
    [(-0.43633, 0.43633), (-1.1868, 4.3284), (-2.5831, 2.5831)],
    [(-1.5359, 1.5359), (0.034907, 3.1067), (-2.4958, -0.20944)],
    [(-1.57202, 1.5359), (0.034907, 3.1067), (-2.4958, -0.20944)],
]).reshape(12, 2)
LEG_VELOCITY_LIMIT = 17.802
LEG_POSITION_LIMITS.setflags(write=False)

# Point offsets relative to the selected nominal toe or toe midpoint, in meters.
# Positive lateral offsets describe a move to the robot's left.
_CURVE_OFFSETS = {
    SIDESTEP: [(0.01, 0.015, 0.075), (0.015, 0.10, 0.12), (0.015, 0.30, 0.055), (0.00, 0.20, 0.00)],
    DIVE: [(0.015, 0.025, 0.11), (0.035, 0.21, 0.25), (0.075, 0.55, 0.16), (0.055, 0.40, 0.025)],
    JUMP: [(0.005, 0.00, 0.06), (0.065, 0.04, 0.80), (0.10, 0.14, 0.78), (0.03, 0.09, 0.035)],
}
_CURVE_SCALE = {SIDESTEP: (0.055, 0.17, 0.07), DIVE: (0.09, 0.24, 0.11), JUMP: (0.10, 0.18, 0.22)}
# Quartic fit to the retargeted T1 swing toe or front-toe midpoint in the
# initial frame. P0 and the landing point are fixed. These are control points,
# so their heights can exceed the height reached by the toe.
_VIDEO_CURVE_OFFSETS = {
    SIDESTEP: [(0.0088, -0.0952, 0.0747), (0.1011, 0.3860, 0.1681),
               (0.0516, 0.2883, -0.0050), (0.0160, 0.2350, 0.0)],
    DIVE: [(0.1590, -0.3338, 0.3128), (0.2574, 0.9750, 0.4499),
           (-0.1048, 0.8880, -0.0050), (0.0420, 0.5000, 0.0)],
    JUMP: [(0.0812, -0.0604, -0.0050), (0.3087, 0.1226, 2.0292),
           (0.2473, 0.4384, 0.0554), (0.0350, 0.2690, 0.0)],
}

# Only the dive height profile changes. The original video arc peaked at
# step 10 and could reach at most 30.9 cm at step 15. These quartic controls
# start with zero vertical speed, peak at step 14 and give 32.832 cm at 15.
# The command range now includes the Keeper prior's ~42 cm interception
# without lifting the entire 0.5 s arc as high as that narrow peak.
_KEEPER_CURVE_OFFSETS = {
    **_VIDEO_CURVE_OFFSETS,
    DIVE: [(x, y, z) for (x, y, _), z in zip(_VIDEO_CURVE_OFFSETS[DIVE], (0., 0.72, 0.23, 0.), strict=True)],
}


def curve_offsets(imitation_mode=LEGACY):
    if validate_imitation_mode(imitation_mode) == KEEPER_V1:
        return _KEEPER_CURVE_OFFSETS
    if imitation_mode == VIDEO_V1:
        return _VIDEO_CURVE_OFFSETS
    return _CURVE_OFFSETS


_MIRROR_XYZ = np.array([1, -1, 1])
_MIRROR_RPY = np.array([-1, 1, -1])
_MIRROR_JOINTS = np.array([-1, 1, 1])

# The three interior keys mark loading, reaching, and absorbing landing. Joint
# entries are radians added to the nominal posture, grouped in the same order as
# the URDF limits. The key poses were checked with T1 link kinematics from a
# 0.391 m nominal base. Height changes are meters and RPY changes are radians.
_PHASES = np.array([0.0, 0.20, 0.52, 0.77, 1.0])
_JOINT_OFFSETS = {
    SIDESTEP: [
        [(0.053, 0.059, -0.344), (-0.069, 0.051, -0.139), (-0.071, -0.026, -0.075), (-0.079, 0.013, -0.122)],
        [(0.400, -0.055, -0.156), (-0.109, -0.090, 0.207), (-0.034, -0.023, -0.162), (-0.095, -0.021, 0.008)],
        [(0.221, -0.197, 0.176), (0.036, 0.018, -0.236), (-0.058, -0.137, -0.098), (-0.103, -0.080, 0.027)],
    ],
    DIVE: [
        [(0.142, 0.097, -0.681), (-0.032, 0.153, -0.573), (-0.099, 0.038, -0.326), (-0.090, 0.053, -0.361)],
        [(0.400, 0.171, -1.257), (0.400, 0.281, -1.290), (0.477, 0.285, -0.631), (0.261, 0.479, -0.732)],
        [(0.352, 0.166, -0.612), (0.400, 0.470, -1.061), (0.267, 0.166, -0.499), (0.185, 0.217, -0.406)],
    ],
    JUMP: [
        [(0.005, 0.144, -0.493), (-0.041, 0.161, -0.533), (-0.018, 0.093, -0.303), (-0.042, 0.103, -0.325)],
        [(0.323, 0.510, -0.984), (0.249, 0.724, -1.250), (0.250, 0.610, -0.462), (0.152, 0.795, -0.494)],
        [(0.014, 0.059, -0.285), (-0.055, 0.111, -0.352), (-0.015, -0.116, -0.116), (-0.034, -0.020, -0.149)],
    ],
}
_HEIGHT_OFFSETS = {
    SIDESTEP: (-0.017, -0.012, -0.009),
    DIVE: (-0.069, -0.109, -0.089),
    JUMP: (-0.069, 0.160, -0.036),
}
_RPY_OFFSETS = {
    SIDESTEP: [(0.075, 0.020, 0.000), (-0.055, 0.000, 0.020), (-0.030, 0.020, 0.020)],
    DIVE: [(0.085, 0.060, 0.000), (-0.280, -0.050, 0.090), (-0.200, 0.025, 0.080)],
    JUMP: [(0.030, 0.070, 0.000), (-0.050, -0.370, 0.036), (0.030, 0.075, 0.017)],
}
_POSE_KEYS = {
    skill: np.pad(
        np.column_stack((np.reshape(joints, (3, 12)), _HEIGHT_OFFSETS[skill], _RPY_OFFSETS[skill])),
        ((1, 1), (0, 0)),
    )
    for skill, joints in _JOINT_OFFSETS.items()
}


def _array(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result


def decode_curve(skill: int, action12, nominal_feet, origin_xyz=None, *, imitation_mode=LEGACY) -> tuple[int, np.ndarray]:
    """Decode a planner action already squashed by tanh in FL/FR toe coordinates.

    P0 is the unmodified nominal toe for sidestep or toe midpoint for dive and
    jump. The lateral coordinate of P2, the second free point, selects the
    mirrored skill. Positive is left. The other components give metric offsets
    around the skill's nominal curve. If given, origin_xyz translates points to
    the caller's target frame after decoding.
    """
    action = _array(action12, (12,), "action12").reshape(4, 3)
    feet = _array(nominal_feet, (2, 3), "nominal_feet")
    if np.max(np.abs(action)) > 1.0 + 1e-6:
        raise ValueError("action12 must contain normalized tanh outputs in [-1, 1]")
    if skill == STAND:
        side = 0
        points = np.broadcast_to(feet.mean(axis=0), (5, 3)).copy()
    else:
        if skill not in _CURVE_OFFSETS:
            raise ValueError(f"unknown goalkeeper skill {skill}")
        side = 1 if action[1, 1] >= 0 else -1
        anchor = feet[int(side < 0)] if skill == SIDESTEP else feet.mean(axis=0)
        offsets = np.asarray(curve_offsets(imitation_mode)[skill])
        if side < 0:
            offsets = offsets * _MIRROR_XYZ
        free = anchor + offsets + np.clip(action, -1, 1) * _CURVE_SCALE[skill]
        free[:, 2] = np.maximum(free[:, 2], anchor[2] - 0.005)
        points = np.vstack((anchor, free))
    if origin_xyz is not None:
        points += _array(origin_xyz, (3,), "origin_xyz")
    return side, points


def reference(skill: int, side: int, phase: float, stand_q, base_height: float, base_rpy) -> tuple[np.ndarray, float, np.ndarray]:
    """Evaluate the full-body imitation reference for one normalized skill phase.

    The arrays contain joint angles in radians and base RPY in radians. The
    nominal pose is used during waiting and recovery. These hand-authored
    quantities are reward targets for the learned controller.
    """
    stand_q = _array(stand_q, (12,), "stand_q")
    base_rpy = _array(base_rpy, (3,), "base_rpy")
    if not np.isfinite([phase, base_height]).all():
        raise ValueError("phase and base_height must be finite scalars")
    if skill == STAND:
        return np.clip(stand_q, *LEG_POSITION_LIMITS.T), float(base_height), base_rpy.copy()
    if skill not in _POSE_KEYS or side not in (-1, 1):
        raise ValueError("a moving skill requires a valid skill and side ±1")
    if phase <= 0 or phase >= 1:
        return np.clip(stand_q, *LEG_POSITION_LIMITS.T), float(base_height), base_rpy.copy()
    key = _POSE_KEYS[skill]
    before = int(np.searchsorted(_PHASES, phase, side="right") - 1)
    within = (phase - _PHASES[before]) / (_PHASES[before + 1] - _PHASES[before])
    # Quintic easing makes each keyframe transition C2 continuous.
    weight = within**3 * (10 + within * (-15 + within * 6))
    delta = key[before] + weight * (key[before + 1] - key[before])
    joints, orientation = delta[:12], delta[13:]
    if side < 0:
        joints = (joints.reshape(4, 3)[[1, 0, 3, 2]] * _MIRROR_JOINTS).ravel()
        orientation = orientation * _MIRROR_RPY
    return (
        np.clip(stand_q + joints, *LEG_POSITION_LIMITS.T),
        float(base_height + delta[12]),
        base_rpy + orientation,
    )
