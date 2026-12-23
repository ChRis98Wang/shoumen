"""Check the registered Keeper scene and USD pitch on CPU without opening Kit."""

import pytest

from shoumen.lab_runtime import configure_headless, is_lab31
from shoumen.soccer.pitch import BALL_FRICTION, BALL_RESTITUTION
from shoumen.soccer.shooting import BALL
from shoumen.tasks.goalkeeper_direct.config.t1 import RELATIVE_PLANNER_TASK_ID


def test_keeper_scene_resolves_headless_xpbd_and_preserves_t1():
    from isaaclab.app.sim_launcher import validate_launch
    from isaaclab.utils import validate
    from isaaclab_newton.physics import XPBDSolverCfg
    from isaaclab_tasks.utils import parse_env_cfg

    from shoumen.tasks.goalkeeper_direct.config.t1.native_train_cfg import GoalkeeperPhysxEnvCfg, PhysxCfg
    from shoumen.tasks.goalkeeper_direct.config.t1.relative_planner_env import RelativePlannerEnv

    cfg = parse_env_cfg(RELATIVE_PLANNER_TASK_ID, device="cuda:0", num_envs=16)
    if is_lab31():
        configure_headless(cfg)
    validate(cfg)
    _, kit = validate_launch(cfg, {"device": "cuda:0", "visualizer": []})
    assert not kit
    assert isinstance(cfg.sim.physics.solver_cfg, XPBDSolverCfg)
    assert cfg.sim.physics.solver_cfg.iterations == 35 and cfg.sim.physics.solver_cfg.enable_restitution
    assert cfg.sim.dt == .002 and cfg.decimation == 50 and cfg.sim.physics.num_substeps == 1
    assert cfg.scene.num_envs == 16 and cfg.observation_space == 205
    assert isinstance(GoalkeeperPhysxEnvCfg().sim.physics, PhysxCfg)
    robot = cfg.scene.robot
    assert not robot.spawn.fix_base and not robot.spawn.merge_fixed_joints and robot.spawn.self_collision
    assert all(a.stiffness == a.damping == 0 for a in robot.actuators.values())
    if is_lab31():
        assert robot.spawn.physics_variant == "physics"
        assert cfg.sim.physics.load_visual_shapes is True
        # Both the single-lane and the batched constructors have a legacy Kit fallback.
        env = object.__new__(RelativePlannerEnv)
        env._is_closed = True
        for n in (1, 16):
            scene = cfg.copy()
            scene.scene.num_envs = n
            env._configure_backend(scene)
            assert not scene.sim.visualizer_cfgs and not scene.sim.default_visualizer_cfg.backend
            assert scene.scene.ground.spawn.size == (30, 20, .1)


def test_pitch_spawns_rigid_ball_with_shell_inertia_and_surface_material():
    from isaaclab.sim.utils.stage import use_stage
    from pxr import Usd, UsdPhysics

    from shoumen.tasks.goalkeeper_direct.config.t1.planner_pitch import PlannerPitchSceneCfg

    cfg = PlannerPitchSceneCfg(num_envs=1, env_spacing=32.)
    stage = Usd.Stage.CreateInMemory()
    with use_stage(stage):
        prim = cfg.ball.spawn.func("/World/Ball", cfg.ball.spawn, translation=(3., 0., .45))
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
        body = UsdPhysics.MassAPI(prim)
        assert body.GetMassAttr().Get() == pytest.approx(BALL.mass)
        assert tuple(body.GetDiagonalInertiaAttr().Get()) == pytest.approx((BALL.inertia,) * 3)
        material, = [UsdPhysics.MaterialAPI(p) for p in stage.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI)]
        assert material.GetStaticFrictionAttr().Get() == pytest.approx(BALL_FRICTION)
        assert material.GetDynamicFrictionAttr().Get() == pytest.approx(BALL_FRICTION)
        assert material.GetRestitutionAttr().Get() == pytest.approx(BALL_RESTITUTION)
