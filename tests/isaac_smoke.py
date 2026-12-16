"""Run the soccer-ball and goal physics smoke on Isaac Lab 3.0 without Kit."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
import math
import os

from shoumen.timing import PHYSICS_HZ

DT = 1 / PHYSICS_HZ
OV_CONTACT_OFFSET = 0.001
DEFLECTOR_CENTER = (0.71, -0.51, 0.47)
DEFLECTOR_SIZE = (0.44, 0.035, 0.32)
DEFLECTOR_YAW = -0.28


def run_smoke(backend: str, dt: float = DT) -> dict:
    import numpy as np
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.app import launch_simulation
    from isaaclab.assets import AssetBaseCfg, RigidObject
    from isaaclab.cloner import CloneCfg, clone_plan_from_env_0, replicate
    from shoumen.soccer.pitch import (
        BALL_FRICTION, BALL_RESTITUTION, CROSSBAR_CENTER_Z, POST_CENTER_Y, POST_RADIUS,
        build_pitch_configs, set_ball_inertia,
    )
    from shoumen.soccer.shooting import BALL, GRAVITY, GoalLine, ShotOutcome, classify_shots

    collision = [sim_utils.UsdPhysicsCollisionCfg()]
    rigid = [sim_utils.UsdPhysicsRigidBodyCfg()]
    if backend == "ovphysx":
        from isaaclab_ov.physics import OvPhysxCfg
        from isaaclab_physx.sim.schemas import PhysxCollisionCfg, PhysxRigidBodyCfg

        physics = OvPhysxCfg()
        # Bounding the speculative-contact gap keeps small-ball impacts from
        # being resolved as soft proximity contacts many ticks before impact.
        collision.append(PhysxCollisionCfg(contact_offset=OV_CONTACT_OFFSET, rest_offset=0.0))
        rigid.append(PhysxRigidBodyCfg(solver_position_iteration_count=8, solver_velocity_iteration_count=4))
    else:
        from isaaclab_newton.physics import NewtonCfg, XPBDSolverCfg

        physics = NewtonCfg(use_cuda_graph=False, solver_cfg=XPBDSolverCfg(iterations=10, enable_restitution=True))

    sim_cfg = sim_utils.SimulationCfg(
        physics=physics, dt=dt, gravity=(0, 0, -GRAVITY), device="cpu",
        create_stage_in_memory=True, save_logs_to_file=False,
    )
    fixtures, ball_cfg = build_pitch_configs(collision_props=collision, rigid_props=rigid)
    # This diagnostic obstacle checks a glancing touch followed by a goal.
    fixtures.append(AssetBaseCfg(
        prim_path="/World/Env_.*/SmokeDeflector",
        spawn=sim_utils.CuboidCfg(
            size=DEFLECTOR_SIZE, collision_props=collision, physics_material=ball_cfg.spawn.physics_material,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=DEFLECTOR_CENTER, rot=(0, 0, math.sin(DEFLECTOR_YAW / 2), math.cos(DEFLECTOR_YAW / 2)),
        ),
    ))

    with launch_simulation(sim_cfg), ExitStack() as cleanup:
        sim = sim_utils.SimulationContext(sim_cfg)
        cleanup.callback(sim.clear_instance)
        plan = clone_plan_from_env_0(CloneCfg(clone_template="/World/Env_{}"), [*fixtures, ball_cfg], 1, 1.0)
        for fixture in fixtures:
            fixture.spawn.func(
                fixture.spawn.spawn_path, fixture.spawn,
                translation=fixture.init_state.pos, orientation=fixture.init_state.rot,
            )
        ball = RigidObject(ball_cfg)
        set_ball_inertia(sim.stage, ball_cfg.spawn.spawn_path)
        replicate(plan)
        sim.reset()

        engine_mass = float(ball.data.body_mass.torch[0, 0])
        engine_inertia = ball.data.body_inertia.torch[0, 0].reshape(3, 3).cpu().numpy()
        np.testing.assert_allclose(engine_mass, BALL.mass, atol=1e-7)
        np.testing.assert_allclose(engine_inertia, np.eye(3) * BALL.inertia, atol=1e-8)
        if backend == "newton_xpbd":
            # XPBD advances maximal-coordinate body state while its articulation view still holds joint initial state.
            manager = sim.physics_manager
            ball_id = manager.get_model().body_label.index(ball_cfg.spawn.spawn_path)

            def live_state():
                state = manager.get_state_0()
                return state.body_q.numpy()[ball_id, :3], state.body_qd.numpy()[ball_id]
        else:
            def live_state():
                return ball.data.root_pos_w.torch[0].numpy(), ball.data.root_vel_w.torch[0].numpy()

        def trajectory(position, linear, angular=(0, 0, 0), *, duration):
            ball.reset()
            pose = ball.data.default_root_pose.torch.clone()
            pose[0, :3] = torch.as_tensor(position, dtype=torch.float32)
            ball.write_root_pose_to_sim_index(root_pose=pose)
            ball.write_root_velocity_to_sim_index(root_velocity=torch.tensor([[*linear, *angular]], dtype=torch.float32))
            count = round(duration / dt)
            history = np.empty((count + 1, 9), dtype=np.float32)
            history[0] = (*position, *linear, *angular)
            for tick in range(1, count + 1):
                ball.write_data_to_sim()
                sim.step(render=False)
                ball.update(dt)
                xyz, twist = live_state()
                history[tick, :3] = xyz
                history[tick, 3:] = twist
            if not np.isfinite(history).all():
                raise AssertionError("nonfinite rigid-body state")
            return history

        def score(history):
            samples = torch.from_numpy(history[:, :3])
            line = GoalLine(num_envs=1, device="cpu")
            for previous, current in zip(samples[:-1], samples[1:]):
                if bool(line.step(previous[None], current[None])[0]):
                    return True
            return False

        # Check no-contact travel against the ballistic model at t = 0.25 s.
        launch = np.array([4.0, 3.0, 1.0])
        velocity = np.array([-6.0, 0.2, 1.5])
        flight = trajectory(launch, velocity, duration=0.25)
        time = dt * (len(flight) - 1)
        expected = launch + velocity * time + np.array([0, 0, -0.5 * GRAVITY * time**2])
        flight_error = float(np.linalg.norm(flight[-1, :3] - expected))
        if flight_error >= 0.004:
            raise AssertionError(f"ballistic position error {flight_error:.6f} m")

        drop = trajectory((4, 3, 1), (0, 0, 0), duration=0.88)
        downward = float(-drop[:, 5].min())
        upward = float(drop[:, 5].max())
        if not (3.9 < downward < 4.5 and 1.2 < upward < downward and drop[:, 2].min() > BALL.radius - 0.02):
            raise AssertionError(f"invalid ground bounce speed or penetration: {downward=}, {upward=}, z_min={drop[:, 2].min()}")

        roll = trajectory((4, 3, BALL.radius), (2, 0, 0), duration=0.55)
        slip = float(abs(roll[-1, 3] - BALL.radius * roll[-1, 7]))
        roll_distance = float(roll[-1, 0] - roll[0, 0])
        if not (0.50 < roll_distance < 1.10 and roll[-1, 7] > 5.0 and slip < 0.30):
            raise AssertionError(f"ground friction did not induce rolling: {roll_distance=}, {slip=}, omega_y={roll[-1, 7]}")

        post = trajectory((0.65, POST_CENTER_Y, 0.50), (-12, 0, 0), duration=0.16)
        post_rebound = float(post[:, 3].max())
        if not (post_rebound > 1.0 and post[:, 0].min() > POST_RADIUS + BALL.radius - 0.028 and not score(post)):
            raise AssertionError(f"12 m/s shot tunneled or failed to rebound: {post_rebound=}, x_min={post[:, 0].min()}")
        crossbar = trajectory((0.65, 0, CROSSBAR_CENTER_Z + 0.008), (-12, 0, 0), duration=0.16)
        crossbar_rebound = float(crossbar[:, 3].max())
        if not (crossbar_rebound > 1.0 and crossbar[:, 0].min() > POST_RADIUS + BALL.radius - 0.028):
            raise AssertionError(f"12 m/s shot tunneled through crossbar: {crossbar_rebound=}")

        direct = trajectory((1.3, 0, 0.56), (-7, 0, 0), duration=0.25)
        outside = trajectory((1.3, 1.15, 0.56), (-7, 0, 0), duration=0.25)
        above = trajectory((1.3, 0, 1.35), (-7, 0, 0), duration=0.25)
        partial = trajectory((0.024, 0, 0.40), (-7, 0, 0), duration=0.008)
        deflected = trajectory((1.2, -0.36, 0.54), (-7, 0, 0), duration=0.36)
        direct_goal, outside_goal, above_goal, partial_goal, deflected_goal = map(
            score, (direct, outside, above, partial, deflected),
        )
        if not -BALL.radius < partial[-1, 0] < 0 or any(
            trial[-1, 0] >= -BALL.radius for trial in (direct, outside, above)
        ):
            raise AssertionError("goal fixtures did not traverse their expected scoring planes")
        lateral_motion = np.flatnonzero(np.abs(deflected[:, 4]) > 0.5)
        if not lateral_motion.size:
            raise AssertionError("The diagnostic shot passed the deflector without a lateral impulse")
        impact_tick = int(lateral_motion[0])
        x, y, z = deflected[impact_tick, :3] - DEFLECTOR_CENTER
        sine, cosine = math.sin(DEFLECTOR_YAW), math.cos(DEFLECTOR_YAW)
        offset = np.array([cosine * x + sine * y, -sine * x + cosine * y, z])
        distance_to_surface = float(np.linalg.norm(np.maximum(np.abs(offset) - np.asarray(DEFLECTOR_SIZE) / 2, 0)))
        touched = distance_to_surface <= BALL.radius + 0.02
        positive = torch.tensor([True])
        negative = torch.tensor([False])
        deflected_outcome = classify_shots(positive, torch.tensor([deflected_goal]), torch.tensor([touched]), negative, negative)
        if (direct_goal, outside_goal, above_goal, partial_goal, touched, int(deflected_outcome[0])) != (
            True, False, False, False, True, int(ShotOutcome.GOAL),
        ):
            raise AssertionError(
                f"scoring fixture mismatch: {direct_goal=}, {outside_goal=}, {above_goal=}, "
                f"{partial_goal=}, {touched=}, {deflected_goal=}, final ball={deflected[-1, :6]}"
            )

        result = {
            "isaaclab_version": version("isaaclab"), "physics_backend": backend, "device": "cpu", "dt_s": dt,
            "physics_version": version("newton" if backend == "newton_xpbd" else "ovphysx"),
            "gravity_m_s2": GRAVITY, "ball_radius_m": BALL.radius, "ball_mass_kg": engine_mass,
            "material_restitution": BALL_RESTITUTION, "material_friction": BALL_FRICTION,
            "ball_inertia_kg_m2": np.diag(engine_inertia).tolist(), "ballistic_error_m": flight_error,
            "drop_impact_speed_m_s": downward, "drop_upward_speed_m_s": upward,
            "drop_effective_restitution": upward / downward, "drop_min_center_z_m": float(drop[:, 2].min()),
            "rolling_distance_m": roll_distance, "rolling_slip_m_s": slip, "post_shot_speed_m_s": 12.0,
            "post_rebound_speed_m_s": post_rebound, "post_min_center_x_m": float(post[:, 0].min()),
            "crossbar_rebound_speed_m_s": crossbar_rebound,
            "direct_goal": direct_goal, "outside_goal": outside_goal, "above_goal": above_goal,
            "partial_crossing_goal": partial_goal, "deflected_goal": deflected_goal,
            "deflection_peak_lateral_speed_m_s": float(np.max(np.abs(deflected[:, 4]))),
            "deflection_time_s": impact_tick * dt, "deflection_surface_distance_m": distance_to_surface,
            "deflector_is_static_fixture": True, "robot_loaded": False,
        }
        if backend == "ovphysx":
            result["contact_offset_per_shape_m"] = OV_CONTACT_OFFSET
            result["solver_iterations"] = {"position": 8, "velocity": 4}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("newton_xpbd", "ovphysx"), default="newton_xpbd")
    parser.add_argument("--dt", choices=(DT, 0.001, 0.0005), type=float, default=DT, help="Physics time step in seconds.")
    args = parser.parse_args()
    if args.backend == "newton_xpbd":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = run_smoke(args.backend, args.dt)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
