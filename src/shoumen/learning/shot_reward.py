"""One-shot T1 catching objective. Only physical evidence earns contact credit."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import torch

from shoumen.learning.front_pair import GAP_DEFAULT_M
from shoumen.ego_clock import PLANNER_PREPARATION_STEPS
from shoumen.learning.planner_catch import CATCH_MIN_BILATERAL_TICKS
from shoumen.timing import CONTROL_HZ

SHOT_V1 = "shot_v1"
CATCH_V2 = "catch_v2"
SHOT_PROFILES = (SHOT_V1, CATCH_V2)


@dataclass(frozen=True)
class CatchSettings:
    preparation_steps: int = PLANNER_PREPARATION_STEPS
    exposures: int = 2
    distance_scale_m: float = 0.32
    width_scale_m: float = 0.06
    approach_gain: float = 0.80
    front_gain: float = 0.55
    bilateral_gain: float = 0.80
    hold_gain: float = 2.00
    final_hold_gain: float = 3.00
    goal_cost: float = 2.50
    fall_cost: float = 3.50
    paper_scale: float = 1.0 / (16 * CONTROL_HZ)  # Per-control integral, independent of policy rate.


CATCH = CatchSettings()


def catch_identity():
    root = Path(__file__).resolve().parent
    digest = sha256()
    for file in ("shot_reward.py", "planner_catch.py", "planner.py"):
        digest.update((root / file).read_bytes())
    tasks = root.parent / "tasks" / "goalkeeper_direct" / "config" / "t1"
    for file in ("planner_env.py", "planner_pitch.py"):
        digest.update((tasks / file).read_bytes())
    return {
        "planner_reward": CATCH_V2,
        "catch": asdict(CATCH),
        "catch_sha256": digest.hexdigest(),
    }


def can_submit(valid):
    """Each true flag denotes one newly delivered, valid camera exposure."""
    return valid.bool().sum(-1) >= CATCH.exposures


def measured_paper_reward(paper):
    """Keep the measured distance, stopped-ball term and 30 cm gate of Eq. (4)."""
    return torch.where(paper.in_range, paper.stopped.float() + 0.6 * paper.toe_distance, 0.0)


class ShotReward:
    """Per-shot running maxima pay increments once, even if the ball rebounds."""

    def __init__(self, num_envs, device):
        self._best = torch.zeros(num_envs, 3, device=device)

    def reset(self, ids):
        self._best[ids] = 0.0

    @torch.no_grad()
    def step(
        self,
        *,
        feet,
        ball,
        committed,
        front_tick,
        bilateral_ticks,
        first_hold,
        scored,
        fell,
        paper,
        valid,
    ):
        safe = valid & ~scored & ~fell
        active = safe & committed
        # All geometry is measured in the same field frame and used only
        # for the reward. Neither future ball motion nor the aim point is used.
        distance = (feet.mean(1) - ball).norm(dim=-1)
        width_error = (feet[:, 0] - feet[:, 1]).norm(dim=-1) - GAP_DEFAULT_M
        near = (1 + (distance / CATCH.distance_scale_m).square()).reciprocal()
        opening = (1 + (width_error / CATCH.width_scale_m).square()).reciprocal()
        score = torch.stack(
            (
                CATCH.approach_gain * near * (0.7 + 0.3 * opening),
                CATCH.front_gain * (front_tick > 0).any(1),
                CATCH.bilateral_gain
                * (bilateral_ticks / CATCH_MIN_BILATERAL_TICKS).clamp(0, 1),
            ),
            dim=-1,
        )
        # Mark passive contact as consumed. A later command cannot claim it.
        score[:, 0].masked_fill_(~committed, 0.0)
        score.masked_fill_(~safe[:, None], 0.0)
        delta = (score - self._best).clamp_min(0.0).masked_fill(~active[:, None], 0.0)
        self._best.copy_(torch.maximum(self._best, score))
        return (
            delta.sum(-1)
            + CATCH.paper_scale * paper.masked_fill(~active, 0.0)
            + CATCH.hold_gain * (first_hold & safe)
        )

    @staticmethod
    def outcome(scored, fell):
        # A fall with a goal is one failed save, not two separate episodes.
        return torch.where(fell, CATCH.fall_cost, CATCH.goal_cost * scored)

    @staticmethod
    def terminal(held, timeout):
        return CATCH.final_hold_gain * (held & timeout)
