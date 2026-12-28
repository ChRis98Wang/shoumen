"""Size-3 ball, on-pitch launch states and an explicit goal-line convention.

The published goalkeeper paper specifies a rigid ball and reports using a size-3
ball on hardware. The dimensions, mass, shell approximation, sampling limits
and scoring convention below are project choices. SI units, field +X to shooter.
"""

from dataclasses import dataclass
from enum import IntEnum
import math

import torch
from torch import Tensor


# Hardware clear opening in metres, measured between the inner post faces
# and from the ground to the underside of the crossbar.
GOAL_WIDTH = 1.80
GOAL_HEIGHT = 1.20
GRAVITY = 9.81


@dataclass(frozen=True)
class SoccerBall:
    circumference: float = 0.61
    mass: float = 0.330

    @property
    def radius(self) -> float:
        return self.circumference / (2 * math.pi)

    @property
    def inertia(self) -> float:
        """Each principal moment for a uniform hollow, thin spherical shell."""
        return (2 / 3) * self.mass * self.radius**2


BALL = SoccerBall()
GOAL_BALL_Y_MAX = GOAL_WIDTH / 2 - BALL.radius
GOAL_BALL_Z_MAX = GOAL_HEIGHT - BALL.radius


@dataclass(frozen=True)
class ShotBatch:
    position: Tensor
    velocity: Tensor
    angular_velocity: Tensor
    target_yz: Tensor
    rolling: Tensor


def sample_shots(count: int, *, generator: torch.Generator, rolling_fraction: float = 1 / 3) -> ShotBatch:
    """Draw engineering test shots. Only reset uses the target and ballistic solution.

    The centre target is at the goal plane x=0. Fly balls are aimed under
    gravity, roll shots begin with no-slip spin. The physics engine determines
    the actual outcome of every shot, including friction, rebound and impact.
    """
    if count < 1 or not 0 <= rolling_fraction <= 1:
        raise ValueError("count must be positive and rolling_fraction must be in [0, 1]")
    u = torch.rand((count, 6), device=generator.device, generator=generator)
    rolling = u[:, 0] < rolling_fraction
    launch_x = 3.7 + 0.6 * u[:, 1]
    launch_y = 1.6 * (u[:, 2] - 0.5)
    h = torch.full_like(launch_x, BALL.radius)
    launch_z = torch.where(rolling, h, 0.16 + 0.44 * u[:, 3])
    speed_x = 4.0 + 4.0 * u[:, 4]
    # Sample the entire clear opening. Post strikes remain possible for oblique shots.
    target_y = (2 * u[:, 5] - 1) * GOAL_BALL_Y_MAX
    target_z = h + torch.rand(count, device=generator.device, generator=generator) * (GOAL_BALL_Z_MAX - h)
    target_z = torch.where(rolling, h, target_z)
    flight = launch_x / speed_x
    speed_y = (target_y - launch_y) / flight
    speed_z = torch.where(rolling, 0.0, (target_z - launch_z) / flight + 0.5 * GRAVITY * flight)
    v = torch.stack((-speed_x, speed_y, speed_z), dim=-1)
    spin = torch.stack((-speed_y, -speed_x, torch.zeros_like(speed_x)), dim=-1) / BALL.radius
    return ShotBatch(
        torch.stack((launch_x, launch_y, launch_z), dim=-1),
        v,
        torch.where(rolling[:, None], spin, 0.0),
        torch.stack((target_y, target_z), dim=-1),
        rolling,
    )


class GoalLine:
    """Score when the whole ball has passed the goal, even after robot contact.

    Test mouth clearance at the interpolated centre-plane crossing. Latch only
    when its trailing edge passes the line. Posts, deflections and rebounds are
    resolved by the simulator. Start each episode in front of the line.
    """

    def __init__(self, num_envs: int, device: str | torch.device = "cpu", ground_tolerance: float = 0.002):
        self.through_mouth = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.scored = torch.zeros_like(self.through_mouth)
        self.ground_tolerance = ground_tolerance

    def reset(self, env_ids=slice(None)) -> None:
        self.through_mouth[env_ids] = False
        self.scored[env_ids] = False

    def step(self, previous: Tensor, current: Tensor) -> Tensor:
        x0, x1 = previous[:, 0], current[:, 0]
        center_crossed = (x0 > 0) & (x1 <= 0)
        dx = x0 - x1
        fraction = x0 / torch.where(dx != 0, dx, 1.0)
        yz = previous[:, 1:] + fraction[:, None] * (current[:, 1:] - previous[:, 1:])
        in_mouth = (
            (yz[:, 0].abs() <= GOAL_BALL_Y_MAX)
            & (yz[:, 1] >= BALL.radius - self.ground_tolerance)
            & (yz[:, 1] <= GOAL_BALL_Z_MAX)
        )
        self.through_mouth = torch.where(center_crossed, in_mouth, self.through_mouth) & (x1 <= 0)
        trailing_edge_crossed = (x0 >= -BALL.radius) & (x1 < -BALL.radius)
        self.scored |= self.through_mouth & trailing_edge_crossed
        return self.scored


class ShotOutcome(IntEnum):
    SAVE = 0
    GOAL = 1
    OFF_TARGET = 2
    FALL = 3
    UNRESOLVED = 4
    OWN_GOAL = 5


def classify_shots(would_score: Tensor, scored: Tensor, robot_touched: Tensor, fell: Tensor, cleared: Tensor) -> Tensor:
    """Evaluate at the end; would_score comes from the same shot on an empty pitch.

    cleared means stopped safely in front or definitively left play. A pending
    ball at timeout remains unresolved and counts in the on-target denominator.
    """
    out = torch.full_like(would_score, int(ShotOutcome.UNRESOLVED), dtype=torch.long)
    out = torch.where(robot_touched & cleared, int(ShotOutcome.SAVE), out)
    out = torch.where(fell, int(ShotOutcome.FALL), out)
    out = torch.where(scored, int(ShotOutcome.GOAL), out)
    out = torch.where(~would_score, int(ShotOutcome.OFF_TARGET), out)
    return torch.where(~would_score & scored, int(ShotOutcome.OWN_GOAL), out)
