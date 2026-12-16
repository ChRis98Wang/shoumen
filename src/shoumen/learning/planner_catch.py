"""Evidence for a ball retained between both T1 front feet."""

from math import hypot

import torch
from torch import Tensor

from shoumen.soccer.shooting import BALL
from shoumen.timing import CONTROL_HZ, PHYSICS_HZ


# Both tests span 100 ms on their respective clocks.
CATCH_MIN_BILATERAL_TICKS = PHYSICS_HZ // 10
CATCH_STABLE_CONTROL_SAMPLES = CONTROL_HZ // 10
CATCH_MAX_RELATIVE_SPEED_MPS = 0.35
CATCH_TOE_BOUNDING_RADIUS_M = hypot(0.022, 0.0125)  # T1-V2 toe cylinder radius and half-length.
CATCH_DISTANCE_TOLERANCE_M = 0.02
CATCH_MAX_TOE_DISTANCE_M = BALL.radius + CATCH_TOE_BOUNDING_RADIUS_M + CATCH_DISTANCE_TOLERANCE_M
CATCH_MAX_DIRECTION_COSINE = -0.5  # The two centre-to-toe rays enclose at least 120 degrees.


def catch_evidence(
    feet_field: Tensor, ball_field: Tensor, ball_relative_velocity: Tensor,
    bilateral_ticks: Tensor, scored: Tensor, upright: Tensor, heading_rad: Tensor | None = None,
) -> Tensor:
    """Evaluate one [N] batch of physical retention candidates.

    Use current FL and FR collider centres [N,2,3], ball centres [N,3], and
    ball velocity relative to the moving front-foot midpoint [N,3]. Positions
    are in the pitch frame where +X points into play and Y spans the goal.
    ``bilateral_ticks`` counts consecutive force-bearing contacts with both
    feet in the current launch. All flags and tick counts have shape [N].
    """
    offsets = feet_field - ball_field[:, None, :]
    lateral = offsets[:, :, 1] if heading_rad is None else (
        heading_rad.cos()[:, None] * offsets[:, :, 1] - heading_rad.sin()[:, None] * offsets[:, :, 0])
    straddles = lateral[:, 0] * lateral[:, 1] < 0
    opposed = torch.nn.functional.cosine_similarity(offsets[:, 0], offsets[:, 1], dim=-1) <= CATCH_MAX_DIRECTION_COSINE
    near_both = (torch.linalg.vector_norm(offsets, dim=-1) <= CATCH_MAX_TOE_DISTANCE_M).all(dim=1)
    slow_relative = torch.linalg.vector_norm(ball_relative_velocity, dim=-1) <= CATCH_MAX_RELATIVE_SPEED_MPS
    front_of_goal = ball_field[:, 0] >= BALL.radius
    return (straddles & opposed & near_both & slow_relative & front_of_goal & upright & ~scored
            & (bilateral_ticks >= CATCH_MIN_BILATERAL_TICKS))
