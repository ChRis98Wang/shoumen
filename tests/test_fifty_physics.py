"""Clock, randomization and reset checks for the 500 Hz Newton / 50 Hz skill path."""

from inspect import signature
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from shoumen.assets.t1_body import HIP_KNEE_KD, HIP_KNEE_KP, WHEEL_DAMPING_KD
from shoumen.learning.motion import SIDESTEP
from shoumen.sim import tracker_dr
from shoumen.sim.randomization import INERTIAL_SCALE
from shoumen.sim.gpu_physics import PHYSICS_DT, PULSE_LATEST, PULSE_TICKS
from shoumen.sim.gpu_task import ACTIVE, RECOVER, WAIT, T1GPUEnv
from shoumen.sim.newton_feedback import T1NewtonBody
from shoumen.timing import (
    ACTION_STEPS, CONTROL_HZ, EPISODE_STEPS, KEY_STEPS, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL,
    PREPARATION_STEPS, SETTLING_TICKS, WAIT_MAX_STEPS, WAIT_MIN_STEPS,
)
from test_gpu_task import _TestPhysics


def test_fifty_clock_and_disturbance_seconds():
    assert (PHYSICS_HZ, CONTROL_HZ, PHYSICS_STEPS_PER_CONTROL) == (500, 50, 10)
    assert PHYSICS_DT == 0.002 and SETTLING_TICKS * PHYSICS_DT == 0.5
    assert (PREPARATION_STEPS, ACTION_STEPS, EPISODE_STEPS) == (10, 25, 500)
    assert (WAIT_MIN_STEPS, WAIT_MAX_STEPS) == (10, 50)
    assert KEY_STEPS == (0, 13, 15, 12)
    assert PULSE_TICKS == 25 and PULSE_LATEST + PULSE_TICKS == 5000
    versions = dict(leg_kp_nm_per_rad=HIP_KNEE_KP, leg_kd_nm_s_per_rad=HIP_KNEE_KD)
    domains = tracker_dr.describe(tracker_dr.resolve(True), versions, "ground")
    assert domains["pulse"]["duration_s"] == 0.050
    assert domains["delay"]["seconds"] == [0, 0.020]


def test_native_newton_defaults_and_mismatched_profiles():
    from shoumen.tasks.goalkeeper_direct.config.t1.native_play_env import open_skill_play_task
    from shoumen.tasks.goalkeeper_direct.config.t1.native_train_cfg import GoalkeeperNewtonBatchEnvCfg
    from shoumen.tasks.goalkeeper_direct.config.t1.native_train_env import GoalkeeperNewtonEnv, open_native_newton_task

    cfg = GoalkeeperNewtonBatchEnvCfg()
    assert (cfg.sim.dt, cfg.decimation, cfg.episode_length_s) == (0.002, 10, 10.0)
    assert (cfg.reward_profile, cfg.imitation_mode, cfg.observation_space) == ("50hz", "keeper_v1", 438)
    for opener in (open_native_newton_task, open_skill_play_task):
        params = signature(opener).parameters
        assert params["imitation_mode"].default == cfg.imitation_mode
        assert params["reward_profile"].default == cfg.reward_profile
    # Both checks must run before creating a device or loading the private T1 assets.
    with pytest.raises(ValueError, match="decimation"):
        GoalkeeperNewtonEnv(cfg.replace(decimation=34))
    with pytest.raises(ValueError, match="keeper_v1"):
        GoalkeeperNewtonEnv(cfg.replace(imitation_mode="video_v1"))


def test_passive_wheel_damping_is_stable_at_minimum_randomized_inertia():
    assert (HIP_KNEE_KP, HIP_KNEE_KD, WHEEL_DAMPING_KD) == (50.0, 1.0, 0.5)
    # T1-V2 URDF: conservative lower bound for both rear wheel axial inertias.
    min_inertia = 0.000837 * INERTIAL_SCALE[0]
    # An isolated spinning wheel must dissipate energy on each explicit PD tick.
    assert abs(1 - PHYSICS_DT * WHEEL_DAMPING_KD / min_inertia) < 1


def test_window_count_is_fixed_across_partial_resets_and_timeout():
    # The stub keeps lane 0 standing and self-collides lane 1 on every control.
    physics = _TestPhysics(4, device="cpu")
    env = T1GPUEnv(4, skills=(SIDESTEP,), device="cpu", physics=physics, randomize=False)
    env.reset(seed=42)
    start = int(env._start[0])
    action = torch.zeros(4, 12)
    counts = [0, 0, 0]
    ticks = 0
    for i in range(500):
        _, _, terminated, truncated, info = env.step(action)
        assert not terminated[0] and terminated[1]
        assert bool(truncated[0]) == (i == 499)
        assert env._frame[1] == 0
        assert physics.last_substeps == 10
        counts[int(info["stage"][0])] += 1
        ticks += physics.last_substeps
    assert ticks == 5000 and env._frame[0] == 0
    assert (counts[WAIT], counts[ACTIVE], counts[RECOVER]) == (start, 25, 475 - start)


def test_pd_recomputes_effort_and_records_clamps_at_each_substep():
    body = T1NewtonBody.__new__(T1NewtonBody)
    body.robot = Mock()
    body.randomize = False
    body._backend_legs = body._leg_ids = torch.tensor([*range(9), 10, 11, 12])
    body._gain = torch.ones(1, 2, 12)
    body._tick = torch.zeros(1, dtype=torch.long)
    body.lower_limits, body.upper_limits = torch.full((12,), -1.), torch.ones(12)
    body._max_effort = torch.full((12,), 32.)
    q, qd = torch.zeros(1, 14), torch.zeros(1, 14)
    q[:, [9, 13]] = 100.  # Rear wheels never enter the leg PD.
    body._joint_values = lambda: (q, qd)
    target = torch.full((1, 12), 0.3)
    target[0, 0] = 2.
    recorded = []
    diagnostics = SimpleNamespace(command=lambda *values: recorded.append(values))
    for tick in range(10):
        q[0, 1] = tick * 0.01
        qd[0, 1] = tick * 0.02
        torque = body.control(target, diagnostics=diagnostics)
        expected = HIP_KNEE_KP * (target - q[:, body._backend_legs]) - HIP_KNEE_KD * qd[:, body._backend_legs]
        torch.testing.assert_close(torque, expected.clamp(-32., 32.))
    assert body._tick.item() == len(recorded) == 10
    for command, limited, saturated in recorded:
        assert command[0, 0] == 1.
        assert limited.sum() == saturated.sum() == 1 and limited[0, 0] and saturated[0, 0]


def test_drive_evidence_catches_a_single_early_tick_and_requires_a_full_window():
    from shoumen.sim.drive_window import DriveWindow
    evidence = DriveWindow(torch.full((12,), 32.), torch.full((12,), 17.8), 2, 10)
    for i in range(10):
        torque, speed = torch.zeros(2, 12), torch.zeros(2, 12)
        loaded = torch.ones(2, 4, dtype=torch.bool)
        if i == 0:
            torque[0, 1] = -40
            speed[1, 2] = -19
        if i < 2:
            loaded[1, 0] = False
        evidence.command(torque, speed)
        if i == 9:
            with pytest.raises(RuntimeError, match="Incomplete"):
                evidence.fractions()
        evidence.contact(loaded)
    saturation, overspeed, duty = evidence.fractions()
    torch.testing.assert_close(saturation, torch.tensor([1/120, 0.]))
    torch.testing.assert_close(overspeed, torch.tensor([0., 1/120]))
    torch.testing.assert_close(duty, torch.tensor([1., .8]))
