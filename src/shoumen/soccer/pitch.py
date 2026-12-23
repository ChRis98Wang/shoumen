"""Native Isaac Lab configurations for the goal, floor and size-3 ball."""

from shoumen.soccer.shooting import BALL, GOAL_HEIGHT, GOAL_WIDTH


POST_RADIUS = 0.04
POST_CENTER_Y = GOAL_WIDTH / 2 + POST_RADIUS
CROSSBAR_CENTER_Z = GOAL_HEIGHT + POST_RADIUS
BALL_RESTITUTION = 0.65
BALL_FRICTION = 0.55
BALL_COLOR = (1.0, 0.35, 0.035)


def build_pitch_configs(*, env_prim="/World/Env_.*", ball_position=(4.0, 3.0, 1.0),
                        collision_props=None, rigid_props=None):
    """Return floor/goal AssetBaseCfg objects and a size-3 RigidObjectCfg.

    Compose the supplied configs into a scene after launching Isaac Lab.
    The goal plane is x=0, with positive x toward the shooter. The inside
    edges of the posts and bar define the shared scoring aperture.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from shoumen.lab_runtime import is_lab31

    if is_lab31():
        from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg as MaterialCfg
    else:
        from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialBaseCfg as MaterialCfg

    if collision_props is None:
        collision_props = sim_utils.UsdPhysicsCollisionCfg()
    if rigid_props is None:
        rigid_props = sim_utils.UsdPhysicsRigidBodyCfg()
    material = MaterialCfg(
        static_friction=BALL_FRICTION, dynamic_friction=BALL_FRICTION, restitution=BALL_RESTITUTION,
    )
    leg = sim_utils.CylinderCfg(
        radius=POST_RADIUS, height=CROSSBAR_CENTER_Z, collision_props=collision_props, physics_material=material,
    )

    def static(name, position, geom):
        return AssetBaseCfg(prim_path=f"{env_prim}/{name}", spawn=geom,
                            init_state=AssetBaseCfg.InitialStateCfg(pos=position))

    fixtures = [
        static("Pitch", (0, 0, -0.05), sim_utils.CuboidCfg(
            size=(30, 20, 0.1), collision_props=collision_props, physics_material=material,
        )),
        static("RightPost", (0, POST_CENTER_Y, CROSSBAR_CENTER_Z / 2), leg),
        static("LeftPost", (0, -POST_CENTER_Y, CROSSBAR_CENTER_Z / 2), leg.copy()),
        static("Crossbar", (0, 0, CROSSBAR_CENTER_Z), sim_utils.CylinderCfg(
            radius=POST_RADIUS, height=2 * POST_CENTER_Y, axis="Y",
            collision_props=collision_props, physics_material=material,
        )),
    ]
    ball = RigidObjectCfg(
        prim_path=f"{env_prim}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=BALL.radius, rigid_props=rigid_props, collision_props=collision_props,
            mass_props=sim_utils.MassCfg(mass=BALL.mass), physics_material=material,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=BALL_COLOR),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=ball_position),
    )
    return fixtures, ball


def set_ball_inertia(stage, prim_path):
    """Author shell inertia after spawning the USD ball and before replicating it."""
    from pxr import Gf, UsdPhysics

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"No ball prim at {prim_path}")
    schema = UsdPhysics.MassAPI(prim)
    if not schema:
        schema = UsdPhysics.MassAPI.Apply(prim)
    schema.CreateDiagonalInertiaAttr(Gf.Vec3f(BALL.inertia))
    schema.CreatePrincipalAxesAttr(Gf.Quatf(1))
