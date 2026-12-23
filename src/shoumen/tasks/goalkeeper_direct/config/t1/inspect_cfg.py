"""Native PhysX scene for inspecting the T1 articulation in Isaac Lab."""

from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.envs.common import ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import CuboidCfg, DomeLightCfg, PreviewSurfaceCfg, SimulationCfg, UrdfFileCfg
from isaaclab.utils.configclass import configclass

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.assets.t1_body import (
    BASE_HEIGHT_M,
    HIP_KNEE_KD,
    HIP_KNEE_KP,
    LEG_JOINTS,
    STANDING,
    WHEEL_DAMPING_KD,
    WHEELS,
)
from shoumen.lab_runtime import is_lab31

if is_lab31():
    from isaaclab.sim import UsdPhysicsCollisionCfg as GroundCollisionCfg
    from isaaclab_isaacsim.physics import PhysxCfg
else:
    from isaaclab_physx.physics import PhysxCfg
    from isaaclab_physx.sim.schemas import PhysxCollisionPropertiesCfg as GroundCollisionCfg


@configclass
class GoalkeeperInspectSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=UrdfFileCfg(
            asset_path=str(DEFAULT_URDF),
            fix_base=False,
            merge_fixed_joints=False,
            self_collision=True,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.2, 0.0, BASE_HEIGHT_M),
            joint_pos=dict(zip(LEG_JOINTS + WHEELS, STANDING + (0.0, 0.0), strict=True)),
        ),
        actuators={
            "legs": ImplicitActuatorCfg(
                joint_names_expr=list(LEG_JOINTS), stiffness=HIP_KNEE_KP, damping=HIP_KNEE_KD,
            ),
            "rear_wheels": ImplicitActuatorCfg(
                joint_names_expr=list(WHEELS), stiffness=0.0, damping=WHEEL_DAMPING_KD,
            ),
        },
    )
    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=CuboidCfg(
            size=(20.0, 20.0, 0.1),
            collision_props=GroundCollisionCfg(),
            visual_material=PreviewSurfaceCfg(diffuse_color=(0.22, 0.24, 0.25)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
        collision_group=-1,
    )
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=DomeLightCfg(intensity=1800.0, color=(0.9, 0.9, 0.9)),
    )


@configclass
class GoalkeeperInspectEnvCfg(DirectRLEnvCfg):
    """Preview 12 leg position offsets and read all 14 joint positions/velocities."""

    sim: SimulationCfg = SimulationCfg(
        device="cuda:0",
        dt=1.0 / 240.0,
        render_interval=8,
        use_fabric=False,
        use_newton_actuators=False,
        physics=PhysxCfg(enable_external_forces_every_iteration=True),
    )
    scene: GoalkeeperInspectSceneCfg = GoalkeeperInspectSceneCfg(
        num_envs=1, env_spacing=2.0, replicate_physics=False,
    )
    viewer: ViewerCfg = ViewerCfg(eye=(1.7, 1.35, 0.95), lookat=(0.2, 0.0, 0.30))
    decimation: int = 8
    seed: int = 0
    episode_length_s: float = 3600.0
    action_space: int = len(LEG_JOINTS)
    observation_space: int = 2 * (len(LEG_JOINTS) + len(WHEELS))
    state_space: int = 0
    action_scale: float = 0.35
    urdf: str | Path = DEFAULT_URDF
    crowd_stage: str | None = None
