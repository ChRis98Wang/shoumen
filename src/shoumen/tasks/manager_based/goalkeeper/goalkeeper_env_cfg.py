"""Native Isaac Lab configurations for the T1 goalkeeper skills."""

import math
from pathlib import Path

import numpy as np

from isaaclab.cloner import grid_transforms
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg,
)
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab_newton.physics import NewtonCfg, XPBDSolverCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_visualizers.kit import KitVisualizerCfg

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.learning.imitation import LEGACY
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP
from shoumen.learning.reward_profiles import PAPER_V1
from shoumen.sim.low_level import CONTROL_HZ, EPISODE_STEPS, PHYSICS_HZ
from shoumen.sim.newton_feedback import make_newton_robot_cfg
from shoumen.sim.physx_feedback import make_ground_cfg, make_robot_cfg

from .inspect_cfg import GoalkeeperInspectSceneCfg
from .mdp import events, observations, rewards, terminations
from .mdp.actions import LegActionCfg
from .mdp.commands import SkillCommandCfg


@configclass
class ActionsCfg:
    legs: LegActionCfg = LegActionCfg()


@configclass
class CommandsCfg:
    trajectory: SkillCommandCfg = SkillCommandCfg()


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        state = ObservationTermCfg(func=observations.skill_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_robot = EventTermCfg(func=events.reset_robot, mode="reset")


@configclass
class RewardsCfg:
    skill = RewardTermCfg(func=rewards.SkillReward, weight=1.0)


@configclass
class TerminationsCfg:
    failed = TerminationTermCfg(func=terminations.failed)
    time_out = TerminationTermCfg(func=terminations.timed_out, time_out=True)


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
class GoalkeeperManagerEnvCfg(ManagerBasedRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(
        device="cuda:0",
        dt=1 / PHYSICS_HZ,
        render_interval=math.ceil(PHYSICS_HZ / CONTROL_HZ),
        use_fabric=False,
        use_newton_actuators=False,
    )
    decimation: int = math.ceil(PHYSICS_HZ / CONTROL_HZ)
    episode_length_s: float = EPISODE_STEPS / CONTROL_HZ
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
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
class PhysxEventsCfg(EventsCfg):
    contacts = EventTermCfg(func=events.prepare_physx_contacts, mode="prestartup")


@configclass
class GoalkeeperPhysxEnvCfg(GoalkeeperManagerEnvCfg):
    events: PhysxEventsCfg = PhysxEventsCfg()
    sim: SimulationCfg = GoalkeeperManagerEnvCfg().sim.replace(
        physics=PhysxCfg(enable_external_forces_every_iteration=True),
    )
    scene: GoalkeeperPhysxSceneCfg = GoalkeeperPhysxSceneCfg(
        num_envs=64, env_spacing=2.0, replicate_physics=False,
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
class GoalkeeperNewtonEnvCfg(GoalkeeperManagerEnvCfg):
    sim: SimulationCfg = GoalkeeperManagerEnvCfg().sim.replace(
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
