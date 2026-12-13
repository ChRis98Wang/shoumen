"""T1 motion references retargeted from the author-published goalkeeping footage."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import NamedTuple

import numpy as np

from shoumen.learning.motion import DIVE, JUMP, LEG_POSITION_LIMITS, SIDESTEP, STAND


SOURCE_URL = "https://zyliatzju.github.io/assets/img/goalkeeper.gif"
SOURCE_SHA256 = "e46f676fb9ef1e5ea0cf112a42d2ae5fad6fd6f9233acc655c3848827e2017bf"


class VideoPose(NamedTuple):
    joint_position: np.ndarray
    base_height: float
    base_rpy: np.ndarray
    base_xy_offset: np.ndarray


@dataclass(frozen=True)
class Keyframe:
    phase: float
    source_frame: int | None
    source_ms: int | None
    event: str
    base_xyz_offset: tuple[float, float, float]
    base_rpy_offset: tuple[float, float, float]
    joint_angles: tuple[float, ...]


# Absolute T1 joint angles at the nominal calibration posture, with FL/FR/RL/RR
# legs each ordered as hip roll, hip pitch, and knee. Only the changes from that
# posture are applied to the caller's standing pose. Base +X is forward, +Y left.
_NOMINAL_Q = (0., .58, -1.25, 0., .58, -1.25, 0., .84, -1.66, 0., .84, -1.66)
_ZERO = (0., 0., 0.)

# Phase compresses the visual event sequence into the controller's 0.5 s skill
# window. Milliseconds are derived from the GIF frame delays, including slow
# motion and edits. The final standing key closes each skill for reset/recovery.
KEYFRAMES = {
    SIDESTEP: (
        Keyframe(0., 6, 860, "stand", _ZERO, _ZERO, _NOMINAL_Q),
        Keyframe(.15, 7, 1000, "load", (0., -.006, -.015), (.025, .020, 0.), (
            -.008, .628, -1.401, -.007, .660, -1.467, -.005, .887, -1.789, -.003, .903, -1.821,
        )),
        Keyframe(.32, 8, 1140, "lift_lead_toe", (.004, .030, .003), (.030, .012, .010), (
            .230, .663, -1.750, -.068, .577, -1.270, -.099, .882, -1.748, -.081, .847, -1.701,
        )),
        Keyframe(.51, 10, 1430, "sweep_lead_toe", (.010, .104, .016), (-.035, -.022, .030), (
            .361, .534, -1.407, -.068, .485, -1.035, -.167, .941, -1.793, -.035, .845, -1.640,
        )),
        Keyframe(.70, 12, 1710, "plant_lead_toe", (.016, .174, -.003), (-.038, .008, .035), (
            .277, .365, -1.049, -.005, .547, -1.265, -.038, .957, -1.822, .059, .898, -1.765,
        )),
        Keyframe(.85, 15, 2140, "trailing_feet_follow", (.016, .222, -.008), (-.020, .007, .018), (
            .139, .481, -1.246, .008, .583, -1.372, .017, .937, -1.792, .068, .910, -1.808,
        )),
        Keyframe(1., 22, 3140, "stand", (.016, .235, 0.), _ZERO, _NOMINAL_Q),
    ),
    DIVE: (
        Keyframe(0., 44, 6290, "stand", _ZERO, _ZERO, _NOMINAL_Q),
        Keyframe(.14, 45, 6430, "load", (.001, .011, -.033), (.025, -.120, .030), (
            -.063, .750, -1.447, -.060, .798, -1.406, -.025, 1.155, -2.043, -.016, 1.170, -2.060,
        )),
        Keyframe(.32, 50, 7140, "rear_support_nose_up", (.010, .058, .028), (-.085, -.760, .320), (
            .100, .550, -1.920, .240, .650, -1.960, .048, 1.868, -2.235, .363, 2.210, -2.235,
        )),
        Keyframe(.47, 56, 8000, "turn_and_extend", (.026, .176, .058), (-.180, -.470, .780), (
            .130, .240, -1.640, .340, .340, -1.740, -.153, 1.547, -2.245, .518, 1.449, -2.074,
        )),
        Keyframe(.63, 60, 8570, "block_low_with_both_front_toes", (.038, .339, -.048), (-.215, -.190, 1.180), (
            .120, .020, -1.250, .365, .120, -1.450, .094, 1.161, -2.282, .619, 1.339, -2.223,
        )),
        Keyframe(.78, 63, 9000, "replant", (.042, .456, -.096), (-.145, -.025, .895), (
            .284, .339, -1.774, .342, .394, -1.838, -.117, 1.014, -2.331, .290, .962, -2.245,
        )),
        Keyframe(.90, 69, 9860, "unload_after_block", (.042, .493, -.038), (-.045, .020, .460), (
            .073, .557, -1.607, -.011, .716, -1.610, .011, .932, -1.992, .198, 1.034, -1.990,
        )),
        Keyframe(1., None, None, "stand", (.042, .500, 0.), _ZERO, _NOMINAL_Q),
    ),
    JUMP: (
        Keyframe(0., 143, 20430, "stand", _ZERO, _ZERO, _NOMINAL_Q),
        Keyframe(.15, 144, 20570, "load", (.006, -.002, -.022), (.014, -.035, .023), (
            -.026, .701, -1.449, -.019, .742, -1.439, .004, 1.019, -1.891, .013, 1.052, -1.936,
        )),
        Keyframe(.33, 147, 21000, "rear_push", (.010, .028, .044), (-.055, -.780, .112), (
            .055, .270, -1.950, -.065, .350, -2.050, .136, 1.923, -2.172, .224, 2.101, -2.200,
        )),
        Keyframe(.49, 150, 21430, "intercept_high_with_both_front_toes", (.020, .086, .162), (-.092, -1.030, .196), (
            .075, -.510, -1.780, -.095, -.300, -1.860, .065, 2.180, -1.915, .120, 2.245, -1.880,
        )),
        Keyframe(.58, 153, 21860, "apex", (.027, .136, .188), (-.130, -.955, .270), (
            .110, -.590, -1.660, -.123, -.435, -1.830, .048, 2.235, -1.847, .104, 2.265, -1.866,
        )),
        Keyframe(.73, 159, 22710, "rear_wheels_descend", (.033, .211, .081), (-.130, -.600, .290), (
            .120, -.120, -1.730, -.120, .120, -1.840, -.040, 1.811, -2.022, -.032, 1.739, -1.845,
        )),
        Keyframe(.87, 163, 23290, "forelegs_absorb_landing", (.035, .244, -.047), (-.095, -.065, .240), (
            .078, .602, -1.643, .093, .775, -1.579, .152, .999, -2.056, .157, 1.136, -2.047,
        )),
        Keyframe(1., None, None, "stand", (.035, .269, 0.), _ZERO, _NOMINAL_Q),
    ),
}


def _curve(keys):
    phases = np.asarray([key.phase for key in keys])
    values = np.asarray([
        (*key.joint_angles, *key.base_xyz_offset, *key.base_rpy_offset) for key in keys
    ])
    values[:, :12] -= _NOMINAL_Q
    intervals = np.diff(phases)[:, None]
    slopes = np.diff(values, axis=0) / intervals
    tangents = np.zeros_like(values)
    # Shape-preserving cubic slopes with zero derivatives at stance boundaries.
    # Adjacent slopes must agree in sign to cross a key without coming to rest.
    w1 = np.broadcast_to(2 * intervals[1:] + intervals[:-1], slopes[:-1].shape)
    w2 = np.broadcast_to(intervals[1:] + 2 * intervals[:-1], slopes[:-1].shape)
    same_direction = slopes[:-1] * slopes[1:] > 0
    tangents[1:-1][same_direction] = (w1[same_direction] + w2[same_direction]) / (
        w1[same_direction] / slopes[:-1][same_direction] + w2[same_direction] / slopes[1:][same_direction]
    )
    return phases, values, tangents


_CURVES = {skill: _curve(keys) for skill, keys in KEYFRAMES.items()}
_REFERENCE_DATA = {
    "source": SOURCE_SHA256,
    "interpolation": "shape-preserving-cubic-with-zero-endpoint-derivatives",
    "skills": {skill: [vars(key) for key in keys] for skill, keys in KEYFRAMES.items()},
}
REFERENCE_FINGERPRINT = sha256(json.dumps(_REFERENCE_DATA, sort_keys=True).encode()).hexdigest()


def sample(skill: int, side: int, phase: float, stand_q, base_height: float, base_rpy) -> VideoPose:
    """Return the mirrored, stance-relative reference in radians and meters.

    Side +1 moves left. Sagittal and lateral preview offsets are expressed in
    the standing heading frame. Outside [0, 1], use the closest endpoint.
    """
    stand_q = np.asarray(stand_q, dtype=float)
    base_rpy = np.asarray(base_rpy, dtype=float)
    if stand_q.shape != (12,) or not np.isfinite(stand_q).all():
        raise ValueError("stand_q must be finite with shape (12,)")
    if base_rpy.shape != (3,) or not np.isfinite(base_rpy).all():
        raise ValueError("base_rpy must be finite with shape (3,)")
    if not np.isfinite([phase, base_height]).all():
        raise ValueError("phase and base_height must be finite")
    if skill == STAND:
        return VideoPose(np.clip(stand_q, *LEG_POSITION_LIMITS.T), float(base_height), base_rpy.copy(), np.zeros(2))
    if skill not in _CURVES or side not in (-1, 1):
        raise ValueError("a moving skill requires a valid skill and side ±1")
    phases, values, tangents = _CURVES[skill]
    phase = float(np.clip(phase, 0., 1.))
    left = min(int(np.searchsorted(phases, phase, side="right")) - 1, len(phases) - 2)
    span = phases[left + 1] - phases[left]
    time = (phase - phases[left]) / span
    smooth = time * time * (3 - 2 * time)
    pose = ((1 - smooth) * values[left] + smooth * values[left + 1]
            + span * time * (1 - time) * ((1 - time) * tangents[left] - time * tangents[left + 1]))
    joints = pose[:12]
    xyz = pose[12:15]
    rpy = pose[15:]
    if side < 0:
        joints = (joints.reshape(4, 3)[[1, 0, 3, 2]] * (-1, 1, 1)).ravel()
        xyz = xyz * (1, -1, 1)
        rpy = rpy * (-1, 1, -1)
    return VideoPose(
        np.clip(stand_q + joints, *LEG_POSITION_LIMITS.T), float(base_height + xyz[2]), base_rpy + rpy, xyz[:2],
    )
