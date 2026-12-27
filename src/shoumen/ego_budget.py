"""Nominal axial shot-speed budget. This calculation never supplies a policy input."""

import math

import torch

from shoumen.assets.t1_joints import STANDING
from shoumen.ego_clock import EGO_TIMING, PLANNER_HZ, PLANNER_PREPARATION_STEPS
from shoumen.learning.front_pair import decode_midpoint_curves
from shoumen.learning.keeper_timing import KeeperTiming
from shoumen.learning.shot_reward import CATCH
from shoumen.perception.ego_depth import EGO
from shoumen.perception.relative_memory import front_toes
from shoumen.timing import CONTROL_HZ, KEY_STEPS


@torch.no_grad()
def speed_budget(launch_x_m=4., base_x_m=.2):
    """Constant speed, first exposure at launch, no misses, first eligible commit.

    X is measured from the goal line. The nominal intercept plane is the
    commanded midpoint of the front feet at the key step with zero coefficients.
    """
    if not math.isfinite(launch_x_m) or not math.isfinite(base_x_m):
        raise ValueError("Supply finite launch and base coordinates")
    timing = KeeperTiming("cpu")
    skills = torch.arange(1, 4)
    stance = front_toes(torch.tensor(STANDING)[None])
    _, points = decode_midpoint_curves(skills, torch.zeros(3, 4, 3), stance.expand(3, -1, -1), tables=timing.tables)
    intercept = base_x_m + (timing.weights[skills] * points[..., 0]).sum(1)
    if launch_x_m <= float(intercept.max()):
        raise ValueError("The ball must start in front of all nominal interception planes")
    rows = []
    for delay in EGO.delay_s:
        second_ready = (CATCH.exposures - 1) / EGO.hz + delay
        decision = math.ceil((second_ready - 1e-8) * PLANNER_HZ) / PLANNER_HZ
        targets = {}
        for skill, name in enumerate(("sidestep", "dive", "jump"), 1):
            contact = decision + (PLANNER_PREPARATION_STEPS + KEY_STEPS[skill]) / CONTROL_HZ
            plane = float(intercept[skill - 1])
            targets[name] = dict(plane_x_m=round(plane, 4), key_ms=round(1000 * contact),
                                 axial_m_s=round((launch_x_m - plane) / contact, 3))
        rows.append(dict(delay_ms=round(delay * 1000), decision_ms=round(decision * 1000), skills=targets))
    return dict(timing=EGO_TIMING, launch_x_m=launch_x_m, base_x_m=base_x_m,
                assumptions="constant axial velocity, launch at exposure, no missed frames, nominal curve",
                delay_endpoints=rows)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-x-m", type=float, default=4.)
    parser.add_argument("--base-x-m", type=float, default=.2)
    options = parser.parse_args()
    print(json.dumps(speed_budget(options.launch_x_m, options.base_x_m), indent=2, allow_nan=False))
