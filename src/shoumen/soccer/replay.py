"""Create and load frozen soccer launches with a Newton empty-goal baseline."""

from contextlib import ExitStack
from importlib.metadata import version
import json
from pathlib import Path

import torch

from shoumen.timing import PHYSICS_HZ
from shoumen.soccer.pitch import BALL_FRICTION, BALL_RESTITUTION, build_pitch_configs, set_ball_inertia
from shoumen.soccer.shooting import BALL, GOAL_HEIGHT, GOAL_WIDTH, GRAVITY, GoalLine, ShotBatch, sample_shots


DT_S = 1.0 / PHYSICS_HZ
DURATION_S = 3.0
PHYSICS_STEPS = round(DURATION_S / DT_S)
XPBD_ITERATIONS = 35
BALL_ORIENTATION_XYZW = (0.0, 0.0, 0.0, 1.0)


def empty_goal_crossings(shots: ShotBatch) -> torch.Tensor:
    """Return each shot's first scoring physics tick, or zero at timeout."""
    import numpy as np
    import warp as wp

    import isaaclab.sim as sim_utils
    from isaaclab.app import launch_simulation
    from isaaclab.assets import RigidObject
    from isaaclab.cloner import CloneCfg, clone_plan_from_env_0, replicate
    from isaaclab_newton.physics import NewtonCfg, XPBDSolverCfg

    count = len(shots.position)
    sim_cfg = sim_utils.SimulationCfg(
        physics=NewtonCfg(
            solver_cfg=XPBDSolverCfg(iterations=XPBD_ITERATIONS, enable_restitution=True),
            num_substeps=1, use_cuda_graph=False,
        ),
        dt=DT_S, gravity=(0.0, 0.0, -GRAVITY), device="cpu",
        create_stage_in_memory=True, save_logs_to_file=False,
    )
    with launch_simulation(sim_cfg, {"headless": True, "visualizer": []}), ExitStack() as cleanup:
        sim = sim_utils.SimulationContext(sim_cfg)
        cleanup.callback(sim.clear_instance)
        fixtures, ball_cfg = build_pitch_configs()
        # Newton isolates collisions by world ID. A common origin avoids any
        # position rounding from subtracting a clone offset at the goal line.
        plan = clone_plan_from_env_0(CloneCfg(clone_template="/World/Env_{}"), [*fixtures, ball_cfg], count, 1.0,
                                    positions=np.zeros((count, 3), dtype=np.float32))
        for fixture in fixtures:
            fixture.spawn.func(fixture.spawn.spawn_path, fixture.spawn,
                               translation=fixture.init_state.pos, orientation=fixture.init_state.rot)
        ball = RigidObject(ball_cfg)
        set_ball_inertia(sim.stage, ball_cfg.spawn.spawn_path)
        replicate(plan)
        sim.reset()

        manager = sim.physics_manager
        model = manager.get_model()
        worlds = torch.from_numpy(model.body_world.numpy())
        ball_ids = torch.argsort(worlds)
        if worlds[ball_ids].tolist() != list(range(count)) or any(not name.endswith("/Ball") for name in model.body_label):
            raise RuntimeError("Expected one independent Newton ball per shot world")
        torch.testing.assert_close(ball.data.body_mass.torch, torch.full((count, 1), BALL.mass))
        torch.testing.assert_close(ball.data.body_inertia.torch.reshape(count, 3, 3),
                                   (torch.eye(3) * BALL.inertia).expand(count, 3, 3))

        # A fresh world per launch avoids stale contacts or solver state from
        # resetting and reusing a lane. Check the written pose in the stepping state.
        pose = torch.cat((shots.position, shots.position.new_tensor(BALL_ORIENTATION_XYZW).expand(count, 4)), dim=1)
        velocity = torch.cat((shots.velocity, shots.angular_velocity), dim=1)
        ball.write_root_pose_to_sim_index(root_pose=pose)
        ball.write_root_velocity_to_sim_index(root_velocity=velocity)
        ball.write_data_to_sim()
        manager.forward()
        state = manager.get_state_0()
        torch.testing.assert_close(wp.to_torch(state.body_q)[ball_ids], pose, rtol=0, atol=1e-7)
        torch.testing.assert_close(wp.to_torch(state.body_qd)[ball_ids], velocity, rtol=0, atol=1e-7)

        line = GoalLine(count)
        previous = shots.position
        goal_tick = torch.zeros(count, dtype=torch.int64)
        for tick in range(1, PHYSICS_STEPS + 1):
            sim.step(render=False)
            state = manager.get_state_0()
            current = wp.to_torch(state.body_q)[ball_ids, :3]
            if not torch.isfinite(current).all():
                raise RuntimeError(f"Non-finite ball position at physics tick {tick}")
            scored = line.step(previous, current)
            goal_tick[scored & (goal_tick == 0)] = tick
            previous = current
        return goal_tick


def make_empty_goal_fixture(seed: int, count: int) -> dict:
    """Sample field-local initial states and score them using the empty pitch."""
    shots = sample_shots(count, generator=torch.Generator(device="cpu").manual_seed(seed))
    goal_ticks = empty_goal_crossings(shots)
    return {
        "schema_version": 1,
        "seed": seed,
        "count": count,
        "on_target_count": int((goal_ticks > 0).sum()),
        "protocol": {
            "launcher": "shoumen.soccer.shooting.sample_shots",
            "sampling_device": "cpu",
            "rolling_fraction": 1 / 3,
            "torch_version": version("torch"),
            "scene": "empty_pitch",
            "coordinate_frame": "pitch_local_x_toward_shooter_z_up_goal_plane_x_0",
            "ball_radius_m": BALL.radius,
            "ball_mass_kg": BALL.mass,
            "ball_inertia_kg_m2": BALL.inertia,
            "ball_orientation_xyzw": BALL_ORIENTATION_XYZW,
            "material_friction": BALL_FRICTION,
            "material_restitution": BALL_RESTITUTION,
            "goal_width_m": GOAL_WIDTH,
            "goal_height_m": GOAL_HEIGHT,
            "scorer": "shoumen.soccer.shooting.GoalLine",
            "ground_tolerance_m": GoalLine(1).ground_tolerance,
            "solver": "newton_xpbd",
            "device": "cpu",
            "isaaclab_version": version("isaaclab"),
            "newton_version": version("newton"),
            "warp_version": version("warp-lang"),
            "solver_iterations": XPBD_ITERATIONS,
            "solver_substeps": 1,
            "enable_restitution": True,
            "gravity_m_s2": [0.0, 0.0, -GRAVITY],
            "physics_dt_s": DT_S,
            "scoring_interval_ticks": 1,
            "duration_s": DURATION_S,
            "physics_steps": PHYSICS_STEPS,
        },
        "shots": [
            {"id": index, "position_m": position, "linear_velocity_m_s": velocity,
             "angular_velocity_rad_s": spin, "target_yz_m": target, "rolling": rolling,
             "would_score": tick > 0, "goal_tick": tick or None}
            for index, (position, velocity, spin, target, rolling, tick) in enumerate(zip(
                shots.position.tolist(), shots.velocity.tolist(), shots.angular_velocity.tolist(),
                shots.target_yz.tolist(), shots.rolling.tolist(), goal_ticks.tolist(), strict=True,
            ))
        ],
    }


def load_empty_goal_fixture(path: str | Path) -> tuple[ShotBatch, torch.Tensor]:
    """Read ordered field-local launches and the boolean empty-goal mask from JSON.

    Row index is the shot ID. Use the saved positions and velocities directly
    instead of redrawing shots from the seed when comparing methods.
    """
    fixture = json.loads(Path(path).read_text(encoding="utf-8"))
    if fixture.get("schema_version") != 1:
        raise ValueError("Unsupported empty-goal fixture schema")
    protocol = fixture.get("protocol", {})
    if protocol.get("physics_dt_s") != DT_S or protocol.get("physics_steps") != PHYSICS_STEPS:
        raise ValueError("Recreate the empty-goal fixture with 500 Hz physics for the current shot clock")
    if (protocol.get("goal_width_m"), protocol.get("goal_height_m")) != (GOAL_WIDTH, GOAL_HEIGHT):
        raise ValueError(f"Recreate the empty-goal fixture with the current {GOAL_WIDTH:.2f} x {GOAL_HEIGHT:.2f} m goal")
    rows = fixture["shots"]
    count = fixture["count"]
    if count < 1 or len(rows) != count or [row["id"] for row in rows] != list(range(count)):
        raise ValueError("Expected contiguous shot IDs in fixture order")

    positions = torch.tensor([row["position_m"] for row in rows], dtype=torch.float32)
    velocity = torch.tensor([row["linear_velocity_m_s"] for row in rows], dtype=torch.float32)
    spin = torch.tensor([row["angular_velocity_rad_s"] for row in rows], dtype=torch.float32)
    target = torch.tensor([row["target_yz_m"] for row in rows], dtype=torch.float32)
    for data, width in ((positions, 3), (velocity, 3), (spin, 3), (target, 2)):
        if data.shape != (count, width) or not torch.isfinite(data).all():
            raise ValueError("Invalid shot vector in empty-goal fixture")
    if any(type(row[key]) is not bool for row in rows for key in ("rolling", "would_score")):
        raise ValueError("Invalid shot flags in empty-goal fixture")
    rolling = torch.tensor([row["rolling"] for row in rows], dtype=torch.bool)
    would_score = torch.tensor([row["would_score"] for row in rows], dtype=torch.bool)
    if int(would_score.sum()) != fixture["on_target_count"]:
        raise ValueError("Empty-goal shot flags disagree with the recorded denominator")
    return ShotBatch(positions, velocity, spin, target, rolling), would_score
