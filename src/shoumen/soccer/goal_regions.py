"""Field-aligned subregions shared by skill evaluations and paired empty-net shots."""

import math


# Archives through 2210c98 predate the goal metadata. These dimensions define
# the historical comparison region independently of the active simulated pitch.
BALL_RADIUS_M = .61 / (2 * math.pi)
LEGACY_GOAL = dict(goal_width_m=1.50, goal_height_m=.90)
GOAL_REGIONS = ("legacy_opening", "left_extension", "right_extension", "top_extension",
                "left_top_corner", "right_top_corner", "unknown")


def goal_region(xyz):
    """Classify a ball centre inside the active opening by legacy whole-ball clearance."""
    if xyz is None:
        return "unknown"
    _, y, z = xyz
    top = z > LEGACY_GOAL["goal_height_m"] - BALL_RADIUS_M
    if abs(y) > LEGACY_GOAL["goal_width_m"] / 2 - BALL_RADIUS_M:
        side = "left" if y > 0 else "right"
        return side + ("_top_corner" if top else "_extension")
    return "top_extension" if top else "legacy_opening"
