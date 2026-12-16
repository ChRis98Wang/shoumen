"""Batch rewards for the IROS 2023 quadrupedal goalkeeper, equations (1)–(5).

Express ball position, toe position and the planned toe curve in metres in
the episode's fixed initial robot frame. Their velocities use the same axes
in metres per second. Keep the initial frame when the robot moves or turns.
Pass actual Bézier control points in metres after decoding the policy action,
excluding the fixed initial point. Reference angles, measured angles and
angular rates must share the same convention as their respective targets.

Pass simulation truth only to reward and evaluation. In particular,
PlannerReward.stopped describes one per-step reward term.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from shoumen.learning.imitation import KEEPER_V1, LEGACY, VIDEO_V1, validate_imitation_mode


def _require_positive(values):
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("Reward scales must be strictly positive and finite")


def _require_convex(weights):
    if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
        raise ValueError("Reward weights must be finite and non-negative")
    if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Reward weights must sum to one")


@dataclass(frozen=True)
class ControlRewardConfig:
    """Engineering defaults. Each rho is the inverse square of a vector-norm scale.

    Position and height scales are in m, toe velocity in m/s, joint position
    and base orientation in rad, angular velocity in rad/s, angular
    acceleration in rad/s², and joint torque in N·m. The quadratic distance
    sums over elements. A Gaussian component gives exp(-1) at its scale.

    Active Keeper and video imitation use separate scales for the front and rear
    joint groups, and for base pitch. Height, roll, and yaw use the same
    scales as the original terms.
    """

    toe_position_rho: float = 1.0 / 0.12**2
    toe_velocity_rho: float = 1.0 / 1.2**2
    joint_position_rho: float = 1.0 / 0.8**2
    base_height_rho: float = 1.0 / 0.10**2
    base_orientation_rho: float = 1.0 / 0.35**2
    angular_velocity_rho: float = 1.0 / 3.0**2
    angular_acceleration_rho: float = 1.0 / 100.0**2
    joint_torque_rho: float = 1.0 / 100.0**2
    imitation_joint_weight: float = 1.0 / 3.0
    imitation_height_weight: float = 1.0 / 3.0
    imitation_orientation_weight: float = 1.0 / 3.0
    smoothing_angular_velocity_weight: float = 1.0 / 3.0
    smoothing_angular_acceleration_weight: float = 1.0 / 3.0
    smoothing_torque_weight: float = 1.0 / 3.0
    wrap_base_rpy: bool = True
    imitation_mode: str = LEGACY
    video_front_joint_position_rho: float = 1.0 / 0.32**2
    video_rear_joint_position_rho: float = 1.0 / 0.48**2
    video_base_pitch_rho: float = 1.0 / 0.16**2

    def __post_init__(self):
        _require_positive((
            self.toe_position_rho, self.toe_velocity_rho, self.joint_position_rho,
            self.base_height_rho, self.base_orientation_rho, self.angular_velocity_rho,
            self.angular_acceleration_rho, self.joint_torque_rho, self.video_front_joint_position_rho,
            self.video_rear_joint_position_rho, self.video_base_pitch_rho,
        ))
        _require_convex((
            self.imitation_joint_weight, self.imitation_height_weight, self.imitation_orientation_weight,
        ))
        _require_convex((
            self.smoothing_angular_velocity_weight, self.smoothing_angular_acceleration_weight,
            self.smoothing_torque_weight,
        ))
        validate_imitation_mode(self.imitation_mode)


@dataclass(frozen=True)
class PlannerRewardConfig:
    """Engineering rho defaults and explicit ablations of the published gates.

    The three rhos are in m⁻². The normalization scales below apply to each
    toe-to-ball norm and to the single norm over all 12 coefficient elements.
    The published stop term is one only for an exact zero speed. Setting
    stop_speed_epsilon_mps to a positive value explicitly enables tolerance
    and counts a speed at or below epsilon as stopped.
    """

    toe_distance_rho: float = 1.0 / 0.30**2
    desired_toe_distance_rho: float = 1.0 / 0.30**2
    coefficient_rho: float = 1.0 / 0.60**2
    gate_radius_m: float = 0.30
    stop_speed_epsilon_mps: float = 0.0

    def __post_init__(self):
        _require_positive((
            self.toe_distance_rho, self.desired_toe_distance_rho, self.coefficient_rho, self.gate_radius_m,
        ))
        epsilon = self.stop_speed_epsilon_mps
        if not math.isfinite(epsilon) or epsilon < 0.0:
            raise ValueError("Stopping tolerance must be finite and non-negative")


@dataclass(frozen=True)
class ControlReward:
    """Per-environment rewards and Gaussian component scores for diagnostics."""

    total: Tensor
    tracking: Tensor
    imitation: Tensor
    smoothing: Tensor
    toe_position: Tensor
    toe_velocity: Tensor
    joint_position: Tensor
    base_height: Tensor
    base_orientation: Tensor
    angular_velocity: Tensor
    angular_acceleration: Tensor
    joint_torque: Tensor


@dataclass(frozen=True)
class PlannerReward:
    """Raw component values plus the distance gate and gated total."""

    total: Tensor
    in_range: Tensor
    stopped: Tensor
    toe_distance: Tensor
    desired_toe_distance: Tensor
    coefficients: Tensor


def _check_inputs(anchor, fields):
    if anchor.ndim == 0 or not anchor.is_floating_point():
        raise ValueError("Expected floating point tensors with a leading batch dimension")
    for name, value, trailing in fields:
        expected = (anchor.shape[0], *trailing)
        if value.shape != expected:
            raise ValueError(f"{name} must have shape {expected}, got {tuple(value.shape)}")
        if value.device != anchor.device or value.dtype != anchor.dtype:
            raise ValueError(f"{name} must share device and dtype with the rest of the batch")


def _height_vector(height):
    return height.squeeze(-1) if height.ndim == 2 and height.shape[1] == 1 else height


def _kernel(error, rho):
    return torch.exp(-rho * error.flatten(start_dim=1).square().sum(dim=1))


def control_reward(
    *,
    toe_position: Tensor,
    desired_toe_position: Tensor,
    toe_velocity: Tensor,
    desired_toe_velocity: Tensor,
    joint_position: Tensor,
    reference_joint_position: Tensor,
    base_height: Tensor,
    reference_base_height: Tensor,
    base_orientation_rpy: Tensor,
    reference_base_orientation_rpy: Tensor,
    base_angular_velocity: Tensor,
    base_angular_acceleration: Tensor,
    joint_torque: Tensor,
    skill_active: Tensor | None = None,
    recovery_quality: Tensor | None = None,
    front_imitation_weight: Tensor | None = None,
    cfg: ControlRewardConfig = ControlRewardConfig(),
) -> ControlReward:
    """Evaluate equations (1)–(3) per environment.

    XYZ and roll/pitch/yaw tensors are (N, 3). Joint tensors are (N, 12) in
    matching order, with the six front-joint angles preceding the six rear
    angles in both Keeper and video mode. Height tensors can be (N,) or (N, 1). Scalar
    results are (N,) and preserve the input device and floating type.

    Keeper and video imitation require a boolean (N,) skill_active mask on the input
    device. The mask identifies the control windows scored against the skill
    reference at the end of the window. Other windows use the weighted
    standing imitation score, as in legacy mode. The individual Gaussian
    component scores use the same diagnostic scales in both modes.

    Only legacy video imitation weights standing by the earlier action
    quality. A missed save keeps full standing credit with Keeper.
    For active Keeper commands, front_imitation_weight (N,) fades the
    front-leg joint prior while the midpoint and toe separation take over.
    Body, hind-leg and standing terms retain their original targets.
    """
    base_height = _height_vector(base_height)
    reference_base_height = _height_vector(reference_base_height)
    _check_inputs(toe_position, (
        ("toe_position", toe_position, (3,)),
        ("desired_toe_position", desired_toe_position, (3,)),
        ("toe_velocity", toe_velocity, (3,)),
        ("desired_toe_velocity", desired_toe_velocity, (3,)),
        ("joint_position", joint_position, (12,)),
        ("reference_joint_position", reference_joint_position, (12,)),
        ("base_height", base_height, ()),
        ("reference_base_height", reference_base_height, ()),
        ("base_orientation_rpy", base_orientation_rpy, (3,)),
        ("reference_base_orientation_rpy", reference_base_orientation_rpy, (3,)),
        ("base_angular_velocity", base_angular_velocity, (3,)),
        ("base_angular_acceleration", base_angular_acceleration, (3,)),
        ("joint_torque", joint_torque, (12,)),
    ))

    toe_pos = _kernel(toe_position - desired_toe_position, cfg.toe_position_rho)
    toe_vel = _kernel(toe_velocity - desired_toe_velocity, cfg.toe_velocity_rho)
    joint_error_squared = (joint_position - reference_joint_position).square()
    height_distance = cfg.base_height_rho * (base_height - reference_base_height).square()
    orientation_error = base_orientation_rpy - reference_base_orientation_rpy
    if cfg.wrap_base_rpy:
        orientation_error = torch.atan2(orientation_error.sin(), orientation_error.cos())
    orientation_error_squared = orientation_error.square()
    joint_pos = torch.exp(-cfg.joint_position_rho * joint_error_squared.sum(dim=1))
    height = torch.exp(-height_distance)
    orientation = torch.exp(-cfg.base_orientation_rho * orientation_error_squared.sum(dim=1))
    angular_vel = _kernel(base_angular_velocity, cfg.angular_velocity_rho)
    angular_acc = _kernel(base_angular_acceleration, cfg.angular_acceleration_rho)
    torque = _kernel(joint_torque, cfg.joint_torque_rho)

    tracking = 0.8 * toe_pos + 0.2 * toe_vel
    imitation = (
        cfg.imitation_joint_weight * joint_pos
        + cfg.imitation_height_weight * height
        + cfg.imitation_orientation_weight * orientation
    )
    if cfg.imitation_mode in (VIDEO_V1, KEEPER_V1):
        if (skill_active is None or skill_active.shape != imitation.shape
                or skill_active.device != imitation.device or skill_active.dtype != torch.bool):
            raise ValueError(f"skill_active must be a boolean (N,) tensor on the input device for {cfg.imitation_mode}")
        front_distance = cfg.video_front_joint_position_rho * joint_error_squared[:, :6].sum(dim=1)
        if cfg.imitation_mode == KEEPER_V1 and front_imitation_weight is not None:
            _check_inputs(toe_position, (("front_imitation_weight", front_imitation_weight, ()),))
            front_distance = front_distance * front_imitation_weight.clamp(0, 1)
        distance = (
            front_distance
            + cfg.video_rear_joint_position_rho * joint_error_squared[:, 6:].sum(dim=1)
            + height_distance
            + cfg.base_orientation_rho * orientation_error_squared[:, ::2].sum(dim=1)
            + cfg.video_base_pitch_rho * orientation_error_squared[:, 1]
        )
        # The reciprocal of the joint distance retains score differences
        # early in training when the reference pose is far from standing.
        if cfg.imitation_mode == VIDEO_V1 and recovery_quality is not None:
            _check_inputs(toe_position, (("recovery_quality", recovery_quality, ()),))
            imitation = imitation * recovery_quality
        imitation = torch.where(skill_active, (1.0 + distance).reciprocal(), imitation)
    smoothing = (
        cfg.smoothing_angular_velocity_weight * angular_vel
        + cfg.smoothing_angular_acceleration_weight * angular_acc
        + cfg.smoothing_torque_weight * torque
    )
    total = 0.5 * tracking + 0.3 * imitation + 0.2 * smoothing
    return ControlReward(total, tracking, imitation, smoothing,
                         toe_pos, toe_vel, joint_pos, height, orientation,
                         angular_vel, angular_acc, torque)


def planner_reward(
    *,
    ball_position: Tensor,
    ball_velocity: Tensor,
    toe_position: Tensor,
    desired_toe_position: Tensor,
    bezier_control_points: Tensor,
    cfg: PlannerRewardConfig = PlannerRewardConfig(),
) -> PlannerReward:
    """Evaluate equations (4)–(5) per environment without classifying the shot.

    Positions and velocity are (N, 3), and the four adjustable points are
    (N, 4, 3). Distance uses the actual end-effector for the active skill.
    """
    _check_inputs(ball_position, (
        ("ball_position", ball_position, (3,)),
        ("ball_velocity", ball_velocity, (3,)),
        ("toe_position", toe_position, (3,)),
        ("desired_toe_position", desired_toe_position, (3,)),
        ("bezier_control_points", bezier_control_points, (4, 3)),
    ))

    actual_error = toe_position - ball_position
    in_range = torch.linalg.vector_norm(actual_error, dim=1) <= cfg.gate_radius_m
    if cfg.stop_speed_epsilon_mps == 0.0:
        # An exactly nonzero vector can have a norm that underflows to zero.
        stopped = ball_velocity.eq(0.0).all(dim=1)
    else:
        stopped = torch.linalg.vector_norm(ball_velocity, dim=1) <= cfg.stop_speed_epsilon_mps

    toe = _kernel(actual_error, cfg.toe_distance_rho)
    desired = _kernel(desired_toe_position - ball_position, cfg.desired_toe_distance_rho)
    coefficients = _kernel(bezier_control_points, cfg.coefficient_rho)
    ungated = stopped.to(ball_position.dtype) + 0.6 * toe + 0.2 * desired + 0.2 * coefficients
    total = torch.where(in_range, ungated, 0.0)
    return PlannerReward(total, in_range, stopped, toe, desired, coefficients)
