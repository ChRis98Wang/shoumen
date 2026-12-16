"""Native Isaac Lab configurations for the T1 goalkeeper skills."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from isaaclab.cloner import grid_transforms
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab_newton.physics import NewtonCfg, XPBDSolverCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_visualizers.kit import KitVisualizerCfg

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.learning.front_pair import GAP_OBS_DIM
from shoumen.learning.imitation import KEEPER_V1, LEGACY
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP
from shoumen.learning.reward_profiles import FIFTY_HZ, PAPER_V1
from shoumen.sim.gpu_task import T1GPUEnv
from shoumen.timing import CONTROL_HZ, EPISODE_STEPS, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL
from shoumen.sim.newton_feedback import make_newton_robot_cfg
from shoumen.sim.physx_feedback import make_ground_cfg, make_robot_cfg

from .inspect_cfg import GoalkeeperInspectSceneCfg


def training_overview(num_envs: int, spacing: float) -> KitVisualizerCfg:
    """Frame the cloned grid from an oblique world-space view."""
    origins, _ = grid_transforms(num_envs, spacing)
    origins = np.asarray(origins)
    lower = origins.min(axis=0)
    upper = origins.max(axis=0)
    center_x, center_y = map(float, (lower + upper)[:2] / 2)
    extent = max(2.0, float(np.max(upper[:2] - lower[:2])) + spacing)
    return KitVisualizerCfg(
        eye=(center_x, center_y - 1.1 * extent, 1.6 * extent),
        lookat=(center_x, center_y, 0.0),
    )


@configclass
class GoalkeeperPhysxSceneCfg(GoalkeeperInspectSceneCfg):
    """Clone the T1 articulation onto a common PhysX ground."""

    robot = make_robot_cfg(GoalkeeperInspectSceneCfg().robot)
    ground = make_ground_cfg(GoalkeeperInspectSceneCfg().ground)


@configclass
class GoalkeeperNewtonSceneCfg(GoalkeeperInspectSceneCfg):
    """Give each native Newton world its own T1 and contact material."""

    robot = make_newton_robot_cfg(GoalkeeperInspectSceneCfg().robot)
    ground = GoalkeeperInspectSceneCfg().ground.replace(prim_path="{ENV_REGEX_NS}/Ground", collision_group=0)
    ground.spawn.size = (2.0, 2.0, 0.1)


@configclass
class GoalkeeperNativeEnvCfg(DirectRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(
        device="cuda:0",
        dt=1 / PHYSICS_HZ,
        render_interval=PHYSICS_STEPS_PER_CONTROL,
        use_fabric=False,
        use_newton_actuators=False,
    )
    decimation: int = PHYSICS_STEPS_PER_CONTROL
    episode_length_s: float = EPISODE_STEPS / CONTROL_HZ
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(T1GPUEnv.action_dim,), dtype=np.float32)
    observation_space: int = T1GPUEnv.obs_dim
    state_space: int = 0
    seed: int = 0

    skill: int = SIDESTEP
    skills: tuple[int, ...] = ()
    randomize: bool = True
    tracker_dr: dict | None = None
    imitation_mode: str = LEGACY
    reward_profile: str = PAPER_V1
    sample_gap_commands: bool = True
    urdf: str | Path = DEFAULT_URDF


@configclass
class GoalkeeperPhysxEnvCfg(GoalkeeperNativeEnvCfg):
    sim: SimulationCfg = GoalkeeperNativeEnvCfg().sim.replace(
        physics=PhysxCfg(enable_external_forces_every_iteration=True),
    )
    scene: GoalkeeperPhysxSceneCfg = GoalkeeperPhysxSceneCfg(
        num_envs=64, env_spacing=2.0, replicate_physics=True,
    )


@configclass
class GoalkeeperPhysxBatchEnvCfg(GoalkeeperPhysxEnvCfg):
    skills: tuple[int, ...] = (SIDESTEP, DIVE, JUMP)


@configclass
class SidestepPhysxEnvCfg(GoalkeeperPhysxEnvCfg):
    skill: int = SIDESTEP


@configclass
class DivePhysxEnvCfg(GoalkeeperPhysxEnvCfg):
    skill: int = DIVE


@configclass
class JumpPhysxEnvCfg(GoalkeeperPhysxEnvCfg):
    skill: int = JUMP


@configclass
class GoalkeeperNewtonEnvCfg(GoalkeeperNativeEnvCfg):
    imitation_mode: str = KEEPER_V1
    reward_profile: str = FIFTY_HZ
    observation_space: int = GAP_OBS_DIM
    sim: SimulationCfg = GoalkeeperNativeEnvCfg().sim.replace(
        physics=NewtonCfg(
            solver_cfg=XPBDSolverCfg(iterations=35, enable_restitution=True),
            num_substeps=1,
            use_cuda_graph=True,
        ),
    )
    scene: GoalkeeperNewtonSceneCfg = GoalkeeperNewtonSceneCfg(
        num_envs=64, env_spacing=2.0, replicate_physics=True,
    )


@configclass
class GoalkeeperNewtonBatchEnvCfg(GoalkeeperNewtonEnvCfg):
    skills: tuple[int, ...] = (SIDESTEP, DIVE, JUMP)


@configclass
class SidestepNewtonEnvCfg(GoalkeeperNewtonEnvCfg):
    skill: int = SIDESTEP


@configclass
class DiveNewtonEnvCfg(GoalkeeperNewtonEnvCfg):
    skill: int = DIVE


@configclass
class JumpNewtonEnvCfg(GoalkeeperNewtonEnvCfg):
    skill: int = JUMP
