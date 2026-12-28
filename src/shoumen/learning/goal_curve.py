"""Keeper midpoint commands for the 1.80 x 1.20 m clear opening.

P2.y and P2.z of the normalized action select the key position. The actual
P2 is solved from the other controls. All coordinates are offsets from P0.
No goal pose, ball state or simulator measurement is a decoder input.
"""

from math import comb
import os

import torch

from shoumen.soccer.shooting import GOAL_HEIGHT, GOAL_WIDTH
from shoumen.timing import ACTION_STEPS, KEY_STEPS


# Old weight files have no decoder tag. Never silently change their actions.
CURVE_PROFILE = os.environ.get("SHOUMEN_KEEPER_CURVE", "legacy")
if CURVE_PROFILE not in ("legacy", "goal180"):
    raise ValueError("SHOUMEN_KEEPER_CURVE must be legacy or goal180")

# |Y| and lift Z in metres relative to the initial front midpoint.
# Adjacent regions overlap. The outer margins keep the legal ball-centre
# limits inside tanh's open range. High corners need both axes on ONE skill.
# Final two columns are nominal lateral landing fraction and P3 lift fraction.
BANDS = (
    (0., 0., 0., 0., 0., 0.),                        # stand
    (0., .37, .03, .39, 1., .06),                    # sidestep
    (.30, GOAL_WIDTH / 2, .03, .66, .78, .42),       # dive
    (0., GOAL_WIDTH / 2, .32, GOAL_HEIGHT, .55, .06),  # jump
)


def key_table(like):
    rows = []
    for step, band in zip(KEY_STEPS, BANDS, strict=True):
        t = step / ACTION_STEPS
        w = [comb(4, i) * t**i * (1 - t)**(4 - i) for i in range(1, 5)]
        if not step:
            w[1] = 1.  # safe division for STAND, whose controls are all zero
        rows.append((*band, *w))
    return like.new_tensor(rows)


def solve_yz(coefficients, sides, table):
    """Return P1..P4 in the YZ plane, preserving independent shape controls."""
    lo, hi, bottom, top, landing, descent, w1, w2, w3, w4 = table.unbind(-1)
    a, b, c, d = coefficients[..., 1:].unbind(1)
    y = sides * (lo + (hi - lo) * b[:, 0].abs())
    z = bottom + .5 * (top - bottom) * (1 + b[:, 1])
    # Shape terms scale down with reach. The last height is near the floor
    # even for a high jump. P3 and P4 lateral positions stay close on landing.
    end_y = y * landing + .06 * y.abs() * d[:, 0]
    p1 = torch.stack((.06 * y.abs() * a[:, 0], .06 * z * (1 + a[:, 1])), 1)
    p3 = torch.stack((end_y + .06 * y.abs() * c[:, 0], z * (descent + .06 * c[:, 1])), 1)
    p4 = torch.stack((end_y, .5 * z.clamp_max(.025) * (1 + d[:, 1])), 1)
    target = torch.stack((y, z), 1)
    p2 = (target - w1[:, None] * p1 - w3[:, None] * p3 - w4[:, None] * p4) / w2[:, None]
    return torch.stack((p1, p2, p3, p4), 1)
