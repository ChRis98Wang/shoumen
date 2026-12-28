"""Check command geometry at the three actual interception steps, without physics."""
import json
from math import ceil
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def audit():
    from shoumen.assets.t1_body import BASE_HEIGHT_M
    from shoumen.assets.t1_joints import STANDING
    from shoumen.learning.front_pair import decode_midpoint_curves
    from shoumen.learning.goal_curve import BANDS, CURVE_PROFILE
    from shoumen.learning.motion import SKILL_NAMES
    from shoumen.perception.relative_memory import front_toes
    from shoumen.soccer.shooting import BALL, GOAL_BALL_Y_MAX, GOAL_BALL_Z_MAX, GOAL_WIDTH, GOAL_HEIGHT
    from shoumen.timing import ACTION_STEPS, KEY_STEPS

    if CURVE_PROFILE != "goal180":
        raise ValueError("Set SHOUMEN_KEEPER_CURVE=goal180 before importing Keeper")
    # Include the exact centreline and both extreme corners. Gap <= 1 cm.
    y = torch.linspace(-GOAL_BALL_Y_MAX, GOAL_BALL_Y_MAX, 2 * ceil(100 * GOAL_BALL_Y_MAX) + 1)
    z = torch.linspace(BALL.radius, GOAL_BALL_Z_MAX, ceil(100 * (GOAL_BALL_Z_MAX - BALL.radius)) + 1)
    targets = torch.cartesian_prod(y, z)
    feet = front_toes(torch.tensor(STANDING)[None])
    feet[:, :, 2] += BASE_HEIGHT_M
    anchor = feet.mean(1)[0, 1:]
    offsets = targets - anchor
    dy, dz = offsets.unbind(1)
    covered = torch.zeros(len(targets), dtype=torch.bool)
    errors, skills = [], {}
    for skill, (lo, hi, bottom, top, *_) in enumerate(BANDS[1:], 1):
        # Select a skill only when BOTH coordinates are reachable together.
        mask = (dy.abs() >= lo) & (dy.abs() < hi) & (dz > bottom) & (dz < top)
        covered |= mask
        coeff = torch.zeros(int(mask.sum()), 4, 3)
        coeff[:, 1, 1] = (dy[mask].abs() - lo) / (hi - lo) * dy[mask].sign()
        coeff[:, 1, 2] = 2 * (dz[mask] - bottom) / (top - bottom) - 1
        ids = torch.full((len(coeff),), skill)
        _, points = decode_midpoint_curves(ids, coeff, feet.expand(len(coeff), -1, -1))
        # Independent de Casteljau evaluation, not the solver's weights.
        for _ in range(4):
            points = torch.lerp(points[:, :-1], points[:, 1:], KEY_STEPS[skill] / ACTION_STEPS)
        errors.append((points[:, 0, 1:] - targets[mask]).norm(dim=-1))
        skills[SKILL_NAMES[skill]] = dict(key=KEY_STEPS[skill], abs_y_m=[lo, hi], lift_m=[bottom, top])
    worst = float(torch.cat(errors).max())
    if not covered.all() or not worst <= 2e-6:
        raise ValueError(f"Uncovered targets: {int((~covered).sum())}, max error {worst} m")
    return dict(curve_profile=CURVE_PROFILE, goal_m=[GOAL_WIDTH, GOAL_HEIGHT],
                anchor_yz_m=anchor.tolist(), grid_points=len(targets), covered=int(covered.sum()),
                max_error_m=worst, ranges=skills, physics=False,
                scope="Nominal stance, goal-line ball-centre YZ. No claim of dynamic reach or save rate.")


if __name__ == "__main__":
    os.environ.setdefault("SHOUMEN_KEEPER_CURVE", "goal180")
    torch.set_num_threads(1)
    print(json.dumps(audit(), indent=2))
