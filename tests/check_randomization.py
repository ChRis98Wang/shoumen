"""Check episode randomization against a native Isaac Lab Newton CPU model."""

from contextlib import redirect_stdout
import json
import os
import sys


def run_smoke() -> dict:
    import numpy as np
    import warp as wp
    from isaaclab import sim as sim_utils
    from isaaclab.app import launch_simulation
    from isaaclab_newton.physics import NewtonBuilderCfg, NewtonCfg, XPBDSolverCfg

    from shoumen.sim.randomization import DynamicsRandomization
    from shoumen.assets.t1_body import T1Body

    dt = 0.002
    physics = NewtonCfg(solver_cfg=XPBDSolverCfg(iterations=12, enable_restitution=True), use_cuda_graph=False)
    cfg = sim_utils.SimulationCfg(device="cpu", dt=dt, gravity=(0.0, 0.0, 0.0), physics=physics,
                                  create_stage_in_memory=True, save_logs_to_file=False)
    with launch_simulation(cfg, {"headless": True, "visualizer": []}):
        sim = sim_utils.SimulationContext(cfg)
        try:
            builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
            robot = T1Body(builder, base_position=(0.2, 0.0, 0.8))
            ground = builder.add_ground_plane()
            sim.reset()
            manager = sim.physics_manager
            model = manager.get_model()
            attrs = ("body_mass", "body_inv_mass", "body_inertia", "body_inv_inertia", "body_com",
                     "shape_material_mu", "shape_material_restitution")
            nominal = {name: getattr(model, name).numpy().copy() for name in attrs}
            randomized = DynamicsRandomization(manager, ground, robot, np.random.default_rng(16),
                                                dt=dt, episode_seconds=0.05)
            ids = randomized.body_ids
            gain_history = []
            for _ in range(3):
                profile = randomized.reset()
                gain_scales = np.asarray((profile["leg_kp_scale"], profile["leg_kd_scale"]))
                assert gain_scales.shape == (2, 12)
                assert np.all((0.8 <= gain_scales) & (gain_scales <= 1.2))
                assert np.unique(gain_scales).size == 24
                np.testing.assert_array_equal(gain_scales, (randomized.kp_scale, randomized.kd_scale))
                gain_history.append(gain_scales)
                mass_scale = np.asarray(profile["link_mass_scale"])
                inertia_scale = np.asarray(profile["link_inertia_scale"])[:, None, None]
                expected = {
                    "body_mass": nominal["body_mass"][ids] * mass_scale,
                    "body_inv_mass": nominal["body_inv_mass"][ids] / mass_scale,
                    "body_inertia": nominal["body_inertia"][ids] * inertia_scale,
                    "body_inv_inertia": nominal["body_inv_inertia"][ids] / inertia_scale,
                    "body_com": nominal["body_com"][ids] + profile["link_com_offset_m"],
                }
                for name, values in expected.items():
                    np.testing.assert_allclose(getattr(model, name).numpy()[ids], values, rtol=1e-6)
                assert 0.5 <= profile["ground_friction"] <= 4.5
                assert 0 <= profile["ground_restitution"] <= 0.5
                np.testing.assert_allclose(model.shape_material_mu.numpy()[ground], profile["ground_friction"])
                np.testing.assert_allclose(model.shape_material_restitution.numpy()[ground], profile["ground_restitution"])
            assert np.all(np.diff(gain_history, axis=0) != 0.0)
            assert np.all(np.min(gain_history, axis=(0, 2)) < 0.9)
            assert np.all(np.max(gain_history, axis=(0, 2)) > 1.1)

            # Verify the world-frame staged impulse against total robot momentum
            # in flight so neither contact nor gravity masks the measurement.
            masses = model.body_mass.numpy()[ids]

            def momentum():
                speed = manager.get_state_0().body_qd.numpy()[ids, :3]
                return np.sum(masses[:, None] * speed, axis=0)

            momentum_before = momentum()
            expected_impulse = np.zeros(3)
            active_ticks = 0
            for tick in range(26):
                active = randomized.perturb(tick)
                forces = manager.get_state_0().body_f.numpy()[robot.base_id].copy()
                assert not randomized.perturb(tick)
                if active:
                    q = wp.quat(*manager.get_state_0().body_q.numpy()[robot.base_id, 3:7])
                    world_force = wp.quat_rotate(q, wp.vec3(*profile["base_force_body_n"]))
                    world_torque = wp.quat_rotate(q, wp.vec3(*profile["base_torque_body_nm"]))
                    np.testing.assert_allclose(forces, (*world_force, *world_torque), atol=1e-6)
                    expected_impulse += forces[:3] * dt
                    active_ticks += 1
                else:
                    assert not forces.any()
                sim.step(render=False)
                assert not manager.get_state_0().body_f.numpy()[robot.base_id].any()
            observed_impulse = momentum() - momentum_before
            assert active_ticks == 25
            impulse_error = float(np.linalg.norm(observed_impulse - expected_impulse))
            assert impulse_error < 0.008, (observed_impulse, expected_impulse)

            randomized.rng = np.random.default_rng(16)
            for scales in gain_history:
                randomized.reset()
                np.testing.assert_array_equal((randomized.kp_scale, randomized.kd_scale), scales)

            for _ in range(20):
                profile = randomized.reset()
                if profile["feedback_delay_frames"] == 1:
                    break
            else:
                raise AssertionError("No one-frame delay in the seeded test")
            first_q, first_rpy = randomized.measure(np.zeros(12), np.zeros(3))
            delayed_q, delayed_rpy = randomized.measure(np.ones(12), np.ones(3))
            assert np.any(first_q) and np.any(first_rpy)
            np.testing.assert_array_equal(first_q, delayed_q)
            np.testing.assert_array_equal(first_rpy, delayed_rpy)
            randomized.reset()
            restarted_q, _ = randomized.measure(np.full(12, 2), np.zeros(3))
            np.testing.assert_allclose(restarted_q, 2.0, atol=0.03)

            randomized.enabled = False
            disabled = randomized.reset()
            np.testing.assert_array_equal((disabled["leg_kp_scale"], disabled["leg_kd_scale"]), np.ones((2, 12)))
            np.testing.assert_array_equal((randomized.kp_scale, randomized.kd_scale), np.ones((2, 12)))
            q = robot.feedback(manager).q
            qd = manager.get_state_0().joint_qd.numpy()[robot.leg_qd]
            target = np.clip(q + 0.05, robot.lower_limits, robot.upper_limits)
            effort_limit = robot.leg_effort_limits
            expected = np.clip(50.0 * (target - q) - qd, -effort_limit, effort_limit)
            effort = robot.control(manager, target, kp_scale=randomized.kp_scale, kd_scale=randomized.kd_scale)
            np.testing.assert_allclose(effort, expected, rtol=1e-6, atol=1e-6)
            for name in attrs:
                np.testing.assert_array_equal(getattr(model, name).numpy(), nominal[name])
            assert not randomized.perturb(0) and not disabled["feedback_delay_frames"]
            q, rpy = randomized.measure(np.arange(12), np.arange(3))
            np.testing.assert_array_equal(q, np.arange(12))
            np.testing.assert_array_equal(rpy, np.arange(3))
            return dict(status="pass", backend=manager.__name__, active_wrench_ticks=active_ticks,
                        applied_impulse_ns=expected_impulse.tolist(), observed_impulse_ns=observed_impulse.tolist(),
                        impulse_error_ns=impulse_error, consecutive_randomization_resets=3,
                        restored_nominal=True, delayed_feedback_no_cross_episode=True)
        finally:
            sim_utils.SimulationContext.clear_instance()


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with redirect_stdout(sys.stderr):
        report = run_smoke()
    print(json.dumps(report, indent=2, allow_nan=False))
