"""Run standalone analytic reward smoke checks on CPU and, if available, CUDA."""

import math
from dataclasses import fields, replace

import torch

from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1
from shoumen.learning.rewards import ControlRewardConfig, PlannerRewardConfig, control_reward, planner_reward
from shoumen.soccer.shooting import GoalLine, ShotOutcome, classify_shots


def _check_outputs(reward, reference, upper):
    for field in fields(reward):
        value = getattr(reward, field.name)
        assert value.shape == (reference.shape[0],), field.name
        assert value.device == reference.device, field.name
        if field.name in ("in_range", "stopped"):
            assert value.dtype == torch.bool
        else:
            assert value.dtype == reference.dtype, field.name
            assert torch.isfinite(value).all(), field.name
            assert (value >= 0.0).all() and (value <= (upper if field.name == "total" else 1.0)).all()


def _expected(actual, values):
    return torch.testing.assert_close(actual, torch.tensor(values, dtype=actual.dtype, device=actual.device))


def _assert_raises_value_error(callback, message):
    try:
        callback()
    except ValueError as error:
        assert message in str(error), str(error)
        return
    raise AssertionError(f"Expected ValueError containing {message!r}")


def check_control(device, dtype):
    xyz = torch.zeros((6, 3), dtype=dtype, device=device)
    joints = xyz.new_zeros((6, 12))
    height = xyz.new_zeros(6)
    position = xyz.clone()
    position[1, 0] = 1.0
    position[2, :2] = 1.0
    position[3, 0] = 1.0
    velocity = xyz.clone()
    velocity[3, 0] = 1.0
    joint_position = joints.clone()
    joint_position[3, 0] = 1.0
    measured_height = height.clone()
    measured_height[3] = 1.0
    orientation = xyz.clone()
    orientation[3, 0] = 1.0
    orientation[4, 2] = math.pi - 0.01
    ref_orientation = xyz.clone()
    ref_orientation[4, 2] = -math.pi + 0.01
    angular_velocity = xyz.clone()
    angular_velocity[3, 1] = 1.0
    angular_acceleration = xyz.clone()
    angular_acceleration[3, 2] = 1.0
    torque = joints.clone()
    torque[3, -1] = 1.0
    torque[5] = 100.0

    args = dict(
        toe_position=position,
        desired_toe_position=xyz,
        toe_velocity=velocity,
        desired_toe_velocity=xyz,
        joint_position=joint_position,
        reference_joint_position=joints,
        base_height=measured_height.unsqueeze(-1),
        reference_base_height=height,
        base_orientation_rpy=orientation,
        reference_base_orientation_rpy=ref_orientation,
        base_angular_velocity=angular_velocity,
        base_angular_acceleration=angular_acceleration,
        joint_torque=torque,
    )
    cfg = ControlRewardConfig(
        toe_position_rho=1.0, toe_velocity_rho=1.0, joint_position_rho=1.0,
        base_height_rho=1.0, base_orientation_rho=1.0, angular_velocity_rho=1.0,
        angular_acceleration_rho=1.0, joint_torque_rho=1.0,
    )
    result = control_reward(**args, cfg=cfg)
    _check_outputs(result, xyz, 1.0)
    e = math.exp(-1.0)
    e2 = math.exp(-2.0)
    one_soft = math.exp(-0.02**2)
    _expected(result.toe_position, [1.0, e, e2, e, 1.0, 1.0])
    _expected(result.toe_velocity, [1.0, 1.0, 1.0, e, 1.0, 1.0])
    _expected(result.base_orientation, [1.0, 1.0, 1.0, e, one_soft, 1.0])
    _expected(result.imitation, [1.0, 1.0, 1.0, e, (2.0 + one_soft) / 3.0, 1.0])
    _expected(result.smoothing, [1.0, 1.0, 1.0, e, 1.0, 2.0 / 3.0])
    _expected(result.total, [
        1.0, 0.5 * (0.8 * e + 0.2) + 0.5, 0.5 * (0.8 * e2 + 0.2) + 0.5,
        e, 0.7 + 0.3 * (2.0 + one_soft) / 3.0, 0.8 + 0.2 * (2.0 / 3.0),
    ])
    assert result.total[0] > result.total[1] > result.total[2]

    unwrapped = control_reward(**args, cfg=replace(cfg, wrap_base_rpy=False))
    _expected(unwrapped.base_orientation[4], math.exp(-(2.0 * math.pi - 0.02)**2))
    reweighted = control_reward(**args, cfg=replace(
        cfg, imitation_joint_weight=0.0, imitation_height_weight=1.0,
        imitation_orientation_weight=0.0, smoothing_angular_velocity_weight=0.0,
        smoothing_angular_acceleration_weight=0.0, smoothing_torque_weight=1.0,
    ))
    torch.testing.assert_close(reweighted.imitation, reweighted.base_height)
    torch.testing.assert_close(reweighted.smoothing, reweighted.joint_torque)

    _assert_raises_value_error(
        lambda: control_reward(**(args | {"joint_torque": torque[:, :-1]})),
        "joint_torque must have shape",
    )
    _assert_raises_value_error(
        lambda: control_reward(**(args | {"base_height": height.to(torch.float16)})), "dtype",
    )

    # Isaac Lab's float32 is checked on every available device. The returned
    # tensor can also take gradients if used by a differentiable experiment.
    differentiable_position = position.detach().requires_grad_(True)
    loss = control_reward(**(args | {"toe_position": differentiable_position}), cfg=cfg).total.sum()
    loss.backward()
    assert differentiable_position.grad.shape == position.shape
    assert differentiable_position.grad[1, 0] < 0.0


def check_video_imitation(device, dtype):
    xyz = torch.zeros((8, 3), dtype=dtype, device=device)
    joints = xyz.new_zeros((8, 12))
    standing_q = xyz.new_tensor([0.0, 0.58, -1.25] * 2 + [0.0, 0.84, -1.66] * 2)
    pose_delta = xyz.new_tensor([0.40, 0.02, -0.25, -0.12, -0.10, 0.20, 0.02, 0.0, -0.16, -0.12, 0.0, 0.0])
    mirror = (pose_delta.reshape(4, 3)[[1, 0, 3, 2]] * xyz.new_tensor([-1, 1, 1])).flatten()
    target_q = (standing_q + pose_delta).expand_as(joints)
    target_height = xyz.new_full((8,), 0.365)
    target_rpy = xyz.new_tensor([0.13, 0.05, -0.03]).expand_as(xyz)
    measured_q = target_q.clone()
    measured_height = target_height.clone()
    measured_rpy = target_rpy.clone()

    # Compare a match, standing still, holding the loading pose, and mirroring.
    measured_q[1] = standing_q
    measured_height[1] = 0.391
    measured_rpy[1] = 0.0
    measured_q[2] = standing_q + 0.35 * pose_delta
    measured_height[2] = 0.381
    measured_rpy[2] = 0.30 * target_rpy[2]
    measured_q[3] = standing_q + mirror
    measured_rpy[3] *= xyz.new_tensor([-1, 1, -1])
    # Matching two terms gives no additive floor when the joints miss.
    measured_q[4] += 0.40
    measured_q[5] += 2.0 / math.sqrt(12)
    # Rows 6 and 7 present the same pose with different phase masks.
    measured_q[6:] = measured_q[1]
    measured_height[6:] = measured_height[1]
    measured_rpy[6:] = measured_rpy[1]

    args = dict(
        toe_position=xyz, desired_toe_position=xyz,
        toe_velocity=xyz, desired_toe_velocity=xyz,
        joint_position=measured_q.requires_grad_(), reference_joint_position=target_q,
        base_height=measured_height.requires_grad_(), reference_base_height=target_height[:, None],
        base_orientation_rpy=measured_rpy.requires_grad_(), reference_base_orientation_rpy=target_rpy,
        base_angular_velocity=xyz, base_angular_acceleration=xyz, joint_torque=joints,
    )
    cfg = ControlRewardConfig(imitation_mode=VIDEO_V1)
    active = torch.tensor([True] * 6 + [False, True], dtype=torch.bool, device=device)
    legacy = control_reward(**args)
    result = control_reward(**args, skill_active=active, cfg=cfg)
    _check_outputs(result, xyz, 1.0)
    assert result.imitation[0] == 1.0
    assert result.imitation[1] < 0.40 < legacy.imitation[1]
    assert result.imitation[1] < result.imitation[2] < 1.0
    assert result.imitation[3] < 0.50
    joint_rho_sum = 6 * (cfg.video_front_joint_position_rho + cfg.video_rear_joint_position_rho)
    _expected(result.imitation[4], 1.0 / (1.0 + 0.40**2 * joint_rho_sum))
    _expected(result.imitation[5], 1.0 / (1.0 + (2.0 / math.sqrt(12))**2 * joint_rho_sum))
    assert result.base_height[4] == result.base_orientation[4] == 1.0
    assert result.imitation[6] == legacy.imitation[6]
    assert result.imitation[7] == result.imitation[1]
    for name in ("tracking", "smoothing", "joint_position", "base_height", "base_orientation"):
        torch.testing.assert_close(getattr(result, name), getattr(legacy, name), rtol=0, atol=0)
    torch.testing.assert_close(result.total, 0.7 + 0.3 * result.imitation)

    recovery_quality = xyz.new_full((8,), 0.35)
    keeper = control_reward(**args, skill_active=active, recovery_quality=recovery_quality,
                            cfg=replace(cfg, imitation_mode=KEEPER_V1))
    torch.testing.assert_close(keeper.imitation, result.imitation, rtol=0, atol=0)
    recovered = control_reward(**args, skill_active=active, recovery_quality=recovery_quality, cfg=cfg)
    torch.testing.assert_close(recovered.imitation[active], result.imitation[active], rtol=0, atol=0)
    torch.testing.assert_close(recovered.imitation[6], 0.35 * legacy.imitation[6])
    torch.testing.assert_close(recovered.total - result.total, 0.3 * (recovered.imitation - result.imitation))
    _assert_raises_value_error(
        lambda: control_reward(**args, skill_active=active, recovery_quality=recovery_quality[:, None], cfg=cfg),
        "recovery_quality must have shape",
    )

    result.imitation.sum().backward()
    for measured, target in ((measured_q, target_q), (measured_height, target_height), (measured_rpy, target_rpy)):
        assert torch.isfinite(measured.grad).all()
        assert measured.grad[0].eq(0.0).all()
        assert ((measured[1] - target[1]) * measured.grad[1]).sum() < 0.0
    assert measured_q.grad[5].abs().sum() > 1e-3

    _assert_raises_value_error(lambda: control_reward(**args, cfg=cfg), "skill_active")
    for wrong_mask in (active[:, None], active.to(dtype)):
        _assert_raises_value_error(lambda: control_reward(**args, skill_active=wrong_mask, cfg=cfg), "skill_active")
    empty = control_reward(**{name: value[:0] for name, value in args.items()}, skill_active=active[:0], cfg=cfg)
    _check_outputs(empty, xyz[:0], 1.0)


def check_video_forelegs_and_pitch(device, dtype):
    xyz = torch.zeros((7, 3), dtype=dtype, device=device)
    standing_q = xyz.new_tensor([0.0, 0.58, -1.25] * 2 + [0.0, 0.84, -1.66] * 2)
    reach_delta = xyz.new_tensor([0.00, -0.256, 0.192])
    target_q = standing_q.expand(7, 12).clone()
    target_q[:, :3] += reach_delta
    target_q[:5, 3:6] += reach_delta
    target_q[:5, 7] += 0.16
    target_height = xyz.new_full((7,), 0.455)
    target_rpy = xyz.clone()
    target_rpy[:, 1] = -0.16
    measured_q, measured_rpy = target_q.clone(), target_rpy.clone()
    measured_rpy[1, 1] = 0.0                   # Both legs reach with pitch locked.
    measured_q[2, :6] = standing_q[:6]        # Both front legs stay in the stance pose.
    measured_q[3, 3:6] = standing_q[3:6]      # Only one leg reaches for a two-leg reference.
    measured_q[4] = standing_q                # Pitch alone matches with the legs stationary.
    measured_q[6, :3] = standing_q[:3]        # The opposite front leg reaches for a one-leg reference.
    measured_q[6, 3:6] += reach_delta
    args = dict(
        toe_position=xyz, desired_toe_position=xyz,
        toe_velocity=xyz, desired_toe_velocity=xyz,
        joint_position=measured_q, reference_joint_position=target_q,
        base_height=target_height, reference_base_height=target_height,
        base_orientation_rpy=measured_rpy, reference_base_orientation_rpy=target_rpy,
        base_angular_velocity=xyz, base_angular_acceleration=xyz, joint_torque=xyz.new_zeros((7, 12)),
    )
    active = torch.ones(7, dtype=torch.bool, device=device)
    result = control_reward(**args, skill_active=active, cfg=ControlRewardConfig(imitation_mode=VIDEO_V1))
    distances = [0.0, 1.0, 2.0, 1.0, 2.0 + (0.16 / 0.48)**2, 0.0, 2.0]
    _expected(result.imitation, [1.0 / (1.0 + error) for error in distances])


def check_planner(device, dtype):
    xyz = torch.zeros((9, 3), dtype=dtype, device=device)
    p3 = xyz.new_tensor(0.3)
    just_far = torch.nextafter(p3, xyz.new_tensor(math.inf))
    tap = torch.finfo(dtype).tiny
    toe = xyz.clone()
    toe[1, 0] = p3
    toe[2, 0] = just_far
    toe[3, 1] = 0.15
    toe[6, 1] = 0.05
    toe[8] = toe[6]
    ball_velocity = xyz.clone()
    ball_velocity[3, 1] = -tap
    ball_velocity[4, 0] = 0.05
    ball_velocity[5, 0] = 0.05 + 1e-4
    ball_velocity[6, 0] = -7.0
    ball_velocity[8] = ball_velocity[6]
    desired_toe = xyz.clone()
    desired_toe[7, 2] = 0.20
    points = xyz.new_zeros((xyz.shape[0], 4, 3))
    points[7, 0, 1] = 0.30
    points[7, 3, 2] = 0.40
    args = dict(
        ball_position=xyz, ball_velocity=ball_velocity, toe_position=toe,
        desired_toe_position=desired_toe, bezier_control_points=points,
    )
    result = planner_reward(**args)
    _check_outputs(result, xyz, 2.0)
    assert result.in_range.tolist() == [True, True, False, True, True, True, True, True, True]
    assert result.stopped.tolist() == [True, True, True, False, False, False, False, True, False]
    expected_moving = 0.6 * math.exp(-(0.05 / 0.30)**2) + 0.4
    _expected(result.total, [
        2.0, 1.4 + 0.6 * math.exp(-1.0), 0.0,
        0.4 + 0.6 * math.exp(-0.25), 1.0, 1.0, expected_moving,
        1.6 + 0.2 * math.exp(-(0.20 / 0.30)**2) + 0.2 * math.exp(-(0.50 / 0.60)**2),
        expected_moving,
    ])
    _expected(result.coefficients[7], math.exp(-(0.50 / 0.60)**2))

    # Rows 6 and 8 share their reward-time state. Exercise the same project
    # evaluator on a later touch-then-goal trajectory and a cleared trajectory.
    previous = xyz.new_tensor([[0.20, 0.05, 0.20], [0.20, 0.05, 0.20]])
    current = xyz.new_tensor([[-0.20, 0.05, 0.20], [0.40, 0.05, 0.20]])
    scored = GoalLine(2, device).step(previous, current)
    would_score = torch.ones_like(scored)
    outcomes = classify_shots(would_score, scored, would_score, torch.zeros_like(scored), ~scored)
    assert outcomes.tolist() == [int(ShotOutcome.GOAL), int(ShotOutcome.SAVE)]
    assert result.total[6] == result.total[8] and 0.0 < result.total[6] < 1.0
    assert not hasattr(result, "success")

    tolerant = planner_reward(**args, cfg=PlannerRewardConfig(stop_speed_epsilon_mps=0.05))
    assert tolerant.stopped.tolist() == [True, True, True, True, True, False, False, True, False]
    _expected(tolerant.total[3:6] - result.total[3:6], [1.0, 1.0, 0.0])
    assert tolerant.total[2] == 0.0
    _assert_raises_value_error(
        lambda: planner_reward(**(args | {"bezier_control_points": xyz.new_zeros((9, 5, 3))})),
        "bezier_control_points must have shape",
    )

    # The module operates on subsets of vector environments, including an
    # empty masked selection, with no Python branch per environment.
    empty = planner_reward(**{name: value[:0] for name, value in args.items()})
    _check_outputs(empty, xyz[:0], 2.0)


def main():
    _assert_raises_value_error(lambda: PlannerRewardConfig(stop_speed_epsilon_mps=-0.1), "tolerance")
    _assert_raises_value_error(lambda: ControlRewardConfig(joint_position_rho=0.0), "positive")
    _assert_raises_value_error(lambda: ControlRewardConfig(imitation_joint_weight=1.0), "sum")
    _assert_raises_value_error(lambda: ControlRewardConfig(imitation_mode="invalid"), "Unknown imitation mode")
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for device in devices:
        for dtype in (torch.float32, torch.float64):
            check_control(device, dtype)
            check_video_imitation(device, dtype)
            check_video_forelegs_and_pitch(device, dtype)
            check_planner(device, dtype)
            print(f"{device} {dtype}: control (1–3) and video imitation, planner (4–5), stop and distance gates passed")


if __name__ == "__main__":
    main()
