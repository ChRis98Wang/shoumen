"""Check the batched task against the scalar motion and control definitions."""

import math
from types import SimpleNamespace
import sys
from unittest.mock import patch

import numpy as np
import torch

from shoumen.assets.t1_body import STANDING
from shoumen.learning.motion import LEG_POSITION_LIMITS, SIDESTEP, STAND, bezier, decode_curve, reference
from shoumen.learning.rewards import control_reward
from shoumen.sim.gpu_task import ACTIVE, INVALID_FIELD_NAMES, RECOVER, SELF_CONTACT, SIMULATION_INVALID, WAIT, T1GPUEnv
from shoumen.sim.low_level import (
    ACTION_SCALE, ACTIVE_STEPS, EPISODE_STEPS, FILTER_HZ, QUALITY_FIRST_STEP, QUALITY_LAST_STEP,
    QUALITY_STEPS, LowLevelEnv,
)


class _TestPhysics:
    def __init__(self, num_envs, *, device, **_):
        def tensor(value):
            return torch.tensor(value, device=device, dtype=torch.float32)

        self.stance = tensor(STANDING)
        self.lower_limits, self.upper_limits = tensor(LEG_POSITION_LIMITS).T
        self.origin = tensor((1.0, 2.0, 0.0)).expand(num_envs, -1)
        self.axes = tensor(((0, -1, 0), (1, 0, 0), (0, 0, 1))).expand(num_envs, -1, -1)
        self.feet = tensor(((0.25, 0.2, 0.04), (0.25, -0.2, 0.04))).expand(num_envs, -1, -1)
        self.toe_shift = tensor(((0.002, -0.003, 0.004), (-0.004, 0.006, 0.001)))
        self.initial = SimpleNamespace(
            q=self.stance.expand(num_envs, -1), rpy=tensor((0.02, -0.01, math.pi / 2)).expand(num_envs, -1),
            toe_positions=self.feet @ self.axes.transpose(1, 2) + self.origin[:, None],
            base_pose=tensor((1, 2, 0.39, 0, 0, 0, 1)).expand(num_envs, -1),
            base_velocity=tensor((0, 0, 0, 0.01, 0.02, 0.03)).expand(num_envs, -1),
        )

    def reset(self, env_mask=None, *, seed=None):
        self.last_reset = env_mask

    def step(self, target, substeps):
        self.last_target = target.clone()
        self.last_substeps = substeps
        self.last_feedback = SimpleNamespace(
            q=self.initial.q + 0.1, rpy=self.initial.rpy + 0.025,
            toe_positions=(self.feet + self.toe_shift) @ self.axes.transpose(1, 2) + self.origin[:, None],
            base_pose=self.initial.base_pose, base_velocity=self.initial.base_velocity + 0.015,
        )
        collision = torch.tensor((False, True, False, False), device=target.device)
        loaded = torch.stack((~collision, ~collision, ~collision, ~collision), dim=1)
        return SimpleNamespace(feedback=self.last_feedback, torque=target * 2.0, loaded=loaded,
                               collision=collision, airborne=collision)


def test_gpu_task_matches_scalar_motion_and_keeps_final_observation(device="cpu"):
    module = SimpleNamespace(T1GPUPhysics=_TestPhysics)
    with patch.dict(sys.modules, {"shoumen.sim.gpu_physics": module}):
        env = T1GPUEnv(4, seed=581, randomize=False, device=device)
    with env:
        obs = env.reset(seed=45)
        tensor_device = obs.device
        assert obs.shape == (4, 436) and obs.isfinite().all()
        assert env.skill_slices == {1: slice(0, 2), 2: slice(2, 3), 3: slice(3, 4)}
        torch.testing.assert_close(obs, env.reset(seed=45))
        original_start = env._start.clone()
        original_points = env._points.clone()
        assert torch.all((6 <= original_start) & (original_start <= 30))
        env.reset(seed=45)
        torch.testing.assert_close(env._points, original_points)

        # Deterministic commands cover both sidestep toes and both curve mirrors.
        coefficients = np.linspace(-1, 1, 48).reshape(4, 4, 3)
        coefficients[:, 1, 1] = [0.7, -0.3, -0.45, 0.65]
        env._side, env._points = env._decode_curves(torch.tensor(coefficients, dtype=torch.float32,
                                                                 device=tensor_device))
        for row, skill in enumerate(env.skill_ids.tolist()):
            side, points = decode_curve(skill, coefficients[row].ravel(), env.physics.feet[row].cpu())
            assert env._side[row] == side
            np.testing.assert_allclose(env._points[row].cpu(), points, atol=3e-7)

        env._frame = env._start + torch.tensor((-1, 0, ACTIVE_STEPS - 1, 0), device=tensor_device)
        env._frame[-1] = EPISODE_STEPS - 1
        env._delay[0] = True
        action = torch.linspace(-1, 1, 48, device=tensor_device).reshape(4, 12)
        before = env._observation()
        after, reward, terminated, truncated, info = env.step(action)
        final = info["final_observation"]
        assert info["stage"].tolist() == [WAIT, ACTIVE, ACTIVE, RECOVER]
        assert info["failure"].tolist() == [0, SELF_CONTACT, 0, 0]
        assert terminated.tolist() == [False, True, False, False]
        assert truncated.tolist() == [False, False, False, True]
        assert env.physics.last_reset.tolist() == [False, True, False, True]
        assert info["recovered"].tolist() == [True, False, True, True]
        assert info["foot_load"].all(1).tolist() == [True, False, True, True]
        assert info["single_step_airborne"].tolist() == [False, True, False, False]
        assert final[:, 15].tolist() == [0.0, np.float32(1 / ACTIVE_STEPS), 1.0, 1.0]
        assert after[:, 15].tolist() == [0.0, 0.0, 1.0, 0.0]
        torch.testing.assert_close(after[::2], final[::2])
        torch.testing.assert_close(final[0, 241:256], before[0, 241:256])
        torch.testing.assert_close(final[2, 241:253], env.physics.last_feedback.q[2])
        torch.testing.assert_close(after[1::2, -12:], env.physics.stance.expand(2, -1))
        assert env.physics.last_substeps == 33

        dt = 0.033
        target = np.clip(np.asarray(STANDING) + ACTION_SCALE * action.cpu().numpy(), *LEG_POSITION_LIMITS.T)
        filtered = np.asarray(STANDING) + -math.expm1(-math.tau * FILTER_HZ * dt) * (target - STANDING)
        np.testing.assert_allclose(final[:, -12:].cpu(), target, atol=3e-7)
        np.testing.assert_allclose(env.physics.last_target.cpu(), filtered, atol=3e-7)

        def batched(value):
            return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=tensor_device)[None]

        for row, skill in enumerate(env.skill_ids.tolist()):
            feet = env.physics.feet[row].cpu().numpy()
            side, points = decode_curve(skill, coefficients[row].ravel(), feet)
            phase = (0, 1 / ACTIVE_STEPS, 1, 1)[row]
            active = row in (1, 2)
            desired, desired_velocity = bezier(points if active else np.repeat(points[:1], 5, axis=0), phase)
            shifted_feet = feet + env.physics.toe_shift.cpu().numpy()
            velocity = (shifted_feet - feet) / dt
            toe = shifted_feet[int(side < 0)] if skill == SIDESTEP else shifted_feet.mean(0)
            toe_velocity = velocity[int(side < 0)] if skill == SIDESTEP else velocity.mean(0)
            q, height, rpy = reference(skill if active else STAND, side, phase, STANDING, 0.39,
                                       env.physics.initial.rpy[row].cpu())
            expected = control_reward(
                toe_position=batched(toe), desired_toe_position=batched(desired),
                toe_velocity=batched(toe_velocity), desired_toe_velocity=batched(desired_velocity),
                joint_position=batched(env.physics.last_feedback.q[row].cpu()), reference_joint_position=batched(q),
                base_height=batched(0.39), reference_base_height=batched(height),
                base_orientation_rpy=batched(env.physics.last_feedback.rpy[row].cpu()),
                reference_base_orientation_rpy=batched(rpy),
                base_angular_velocity=batched(env.physics.last_feedback.base_velocity[row, 3:].cpu()),
                base_angular_acceleration=batched([0.015 / dt] * 3), joint_torque=batched(filtered[row] * 2),
            )
            torch.testing.assert_close(reward[row], expected.total[0], atol=2e-6, rtol=0)

        for expected_ticks in (33, 34):
            _, _, _, _, info = env.step(action)
            assert info["physics_steps"].tolist() == [expected_ticks] * 4
        assert env.set_skill(3, seed=46).shape == (4, 436)
        assert env.skill_slices == {3: slice(0, 4)}


def test_nonfinite_physics_resets_only_affected_world(device="cpu"):
    module = SimpleNamespace(T1GPUPhysics=_TestPhysics)
    with patch.dict(sys.modules, {"shoumen.sim.gpu_physics": module}):
        env = T1GPUEnv(4, seed=581, randomize=False, device=device)
    with env:
        initial = env.reset()
        step = env.physics.step

        def corrupt_torque(target, substeps):
            result = step(target, substeps)
            result.torque[2, 1] = torch.nan
            return result

        env.physics.step = corrupt_torque
        actions = initial.new_zeros((4, 12))
        obs, reward, terminated, truncated, info = env.step(actions)
        assert info["simulation_invalid"].tolist() == [False, False, True, False]
        assert info["failure"].tolist() == [0, SELF_CONTACT, SIMULATION_INVALID, 0]
        assert info["invalid_fields"][2] == sum(1 << INVALID_FIELD_NAMES.index(name) for name in ("torque", "smoothing"))
        assert terminated[2] and not truncated[2] and reward[2] == 0
        assert info["final_observation"][2].eq(0).all() and obs.isfinite().all()
        assert env._frame.tolist() == [1, 0, 0, 1]
        env.physics.step = step
        _, reward, _, _, info = env.step(actions)
        assert reward.isfinite().all() and not info["simulation_invalid"].any()


def test_video_reference_uses_the_same_post_step_boundary_for_cpu_and_batch():
    from shoumen.learning.imitation import VIDEO_V1
    from shoumen.learning.video_motion import sample

    physics = _TestPhysics(4, device="cpu")
    env = T1GPUEnv(4, skills=(SIDESTEP,), randomize=False, device="cpu", physics=physics,
                   imitation_mode=VIDEO_V1)
    env.reset()
    coefficients = torch.tensor(
        [[0.0] * 5 + [side] + [0.0] * 6 for side in (1, -1, 1, -1)],
    )
    env._side, env._points = env._decode_curves(coefficients.reshape(4, 4, 3))
    ages = (-1, 0, ACTIVE_STEPS // 2, ACTIVE_STEPS - 1)
    env._frame = env._start + torch.tensor(ages)
    control = env.begin_control(torch.zeros(4, 12))
    window = physics.step(control.filtered, control.substeps)
    measured = window.feedback
    with patch("shoumen.sim.gpu_task.control_reward", wraps=control_reward) as capture_batch:
        batch_reward, _, _, info = env.finish_control(control, window)
    assert info["stage"].tolist() == [WAIT, ACTIVE, ACTIVE, ACTIVE]
    assert info["final_observation"][:, 15].tolist() == [
        0.0, np.float32(1 / ACTIVE_STEPS), np.float32((ages[2] + 1) / ACTIVE_STEPS), 1.0,
    ]

    for row, age in enumerate(ages):
        cpu = LowLevelEnv(SIDESTEP, randomize=False, imitation_mode=VIDEO_V1)
        cpu.frame, cpu.start = 30 + age, 30
        cpu.side, cpu.points = decode_curve(SIDESTEP, coefficients[row].numpy(), physics.feet[row].numpy(),
                                            imitation_mode=VIDEO_V1)
        assert cpu.side == env._side[row].item()
        np.testing.assert_allclose(cpu.points, env._points[row].numpy(), atol=3e-7)
        cpu.rest_points = np.repeat(cpu.points[:1], 5, axis=0)
        cpu.initial = SimpleNamespace(base_pose=physics.initial.base_pose[row].numpy(),
                                      rpy=physics.initial.rpy[row].numpy())
        measured_cpu = SimpleNamespace(**{key: value[row].numpy() for key, value in vars(measured).items()})
        cpu.robot = SimpleNamespace(feedback=lambda _: measured_cpu,
                                    base_vel=lambda _: measured_cpu.base_velocity)
        cpu.manager = None
        cpu.origin, cpu.axes = physics.origin[row].numpy(), physics.axes[row].numpy()
        cpu.feet = physics.feet[row].numpy()
        cpu.omega = physics.initial.base_velocity[row, 3:].numpy()
        cpu.dynamics = SimpleNamespace(measure=lambda q, rpy: (q, rpy))
        cpu.q_hist = np.tile(cpu.stance, (16, 1))
        cpu.rpy_hist = np.tile(cpu.initial.rpy, (16, 1))
        cpu.action_hist = np.tile(cpu.stance, (15, 1))
        stage, points, phase = cpu._command()
        scalar_window = SimpleNamespace(
            stage=stage, points=points, phase=phase, substeps=control.substeps,
            target=control.target[row].numpy(), torque=window.torque[row].numpy(),
            loaded=window.loaded[row].tolist(), collision=window.collision[row].item(),
            airborne=window.airborne[row].item(),
        )
        with patch("shoumen.sim.low_level.control_reward", wraps=control_reward) as capture_cpu:
            _, scalar_reward, _, _, _ = cpu.finish_control(scalar_window)
        scalar_args = capture_cpu.call_args.kwargs
        batch_args = capture_batch.call_args.kwargs
        expected = sample(SIDESTEP if age >= 0 else STAND, cpu.side, max(0, age + 1) / ACTIVE_STEPS,
                          STANDING, cpu.initial.base_pose[2], cpu.initial.rpy)
        for key, field in (("reference_joint_position", expected.joint_position),
                           ("reference_base_height", expected.base_height),
                           ("reference_base_orientation_rpy", expected.base_rpy)):
            torch.testing.assert_close(scalar_args[key][0], torch.tensor(field, dtype=torch.float32))
            torch.testing.assert_close(scalar_args[key][0], batch_args[key][row])
        assert scalar_args["skill_active"][0].item() == batch_args["skill_active"][row].item() == (age >= 0)
        torch.testing.assert_close(torch.tensor(scalar_reward), batch_reward[row], atol=2e-6, rtol=0)
        expected_quality = 0.0
        if QUALITY_FIRST_STEP <= age + 1 <= QUALITY_LAST_STEP:
            expected_quality = info["imitation"][row].item() / QUALITY_STEPS
        assert math.isclose(cpu._recovery_quality, expected_quality, abs_tol=1e-7)
        torch.testing.assert_close(env._recovery_quality[row], torch.tensor(expected_quality))


def test_video_recovery_uses_only_five_active_windows_and_resets_independently():
    from shoumen.learning.imitation import VIDEO_V1

    physics = _TestPhysics(4, device="cpu")
    env = T1GPUEnv(4, randomize=False, device="cpu", physics=physics, imitation_mode=VIDEO_V1)
    env.reset()
    actions = torch.zeros(4, 12)
    env._frame = env._start + QUALITY_FIRST_STEP - 2
    scores = []
    for phase_index in range(QUALITY_FIRST_STEP - 1, QUALITY_LAST_STEP + 2):
        control = env.begin_control(actions)
        window = physics.step(control.filtered, control.substeps)
        _, _, _, info = env.finish_control(control, window)
        if QUALITY_FIRST_STEP <= phase_index <= QUALITY_LAST_STEP:
            scores.append(info["imitation"])
    expected = torch.stack(scores).mean(0)
    torch.testing.assert_close(env._recovery_quality, expected)

    env._frame = env._start + torch.tensor((ACTIVE_STEPS, -1, ACTIVE_STEPS, -1))
    control = env.begin_control(actions)
    window = physics.step(control.filtered, control.substeps)
    with patch("shoumen.sim.gpu_task.control_reward", wraps=control_reward) as capture:
        reward, _, _, info = env.finish_control(control, window)
    args = capture.call_args.kwargs
    gate = torch.where(info["stage"] == RECOVER, expected, 1.0)
    torch.testing.assert_close(args["recovery_quality"], gate)
    raw = control_reward(**{**args, "recovery_quality": None})
    torch.testing.assert_close(info["imitation"], raw.imitation * gate)
    torch.testing.assert_close(reward, raw.total + 0.3 * raw.imitation * (gate - 1))

    reset_mask = torch.tensor([True, False, True, False])
    env._reset_episodes(reset_mask)
    torch.testing.assert_close(env._recovery_quality, expected.masked_fill(reset_mask, 0))


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    test_gpu_task_matches_scalar_motion_and_keeps_final_observation(device)
    test_nonfinite_physics_resets_only_affected_world(device)
    test_video_reference_uses_the_same_post_step_boundary_for_cpu_and_batch()
    test_video_recovery_uses_only_five_active_windows_and_resets_independently()
