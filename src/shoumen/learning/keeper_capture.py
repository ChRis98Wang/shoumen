"""Training reward for a controlled two-toe catch. Never part of policy inputs."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import torch

from shoumen.learning.front_pair import GAP_DEFAULT_M, PAIR_CAPTURE_SCALE_M
from shoumen.learning.planner_catch import CATCH_MAX_RELATIVE_SPEED_MPS, CATCH_MIN_BILATERAL_TICKS
from shoumen.soccer.shooting import BALL
from shoumen.timing import CONTROL_HZ


@dataclass(frozen=True)
class CaptureSettings:
    geometry_gain: float = 0.25
    braking_gain: float = 0.35
    duration_gain: float = 0.55
    target_gap_m: float = GAP_DEFAULT_M
    toe_tolerance_m: float = PAIR_CAPTURE_SCALE_M
    retained_speed_mps: float = CATCH_MAX_RELATIVE_SPEED_MPS
    reduction_scale_mps: float = 1.0
    sustained_ticks: int = CATCH_MIN_BILATERAL_TICKS
    follow_through_steps: int = CONTROL_HZ // 10


CAPTURE = CaptureSettings()


def capture_identity():
    return dict(name="keeper-capture-v1", **asdict(CAPTURE),
                sha256=sha256(Path(__file__).read_bytes()).hexdigest())


class KeeperCaptureReward:
    """One running maximum per shot, using simultaneous evidence at 50 Hz."""

    def __init__(self, num_envs, device):
        self._best = torch.zeros(num_envs, device=device)
        self._incoming = torch.zeros_like(self._best)
        self._since_touch = torch.zeros_like(self._best, dtype=torch.long)
        self._target_y = self._best.new_tensor([0.5, -0.5]) * CAPTURE.target_gap_m

    def reset(self, ids):
        self._best[ids] = 0.
        self._incoming[ids] = 0.
        self._since_touch[ids] = 0

    @torch.no_grad()
    def step(self, *, feet, ball, ball_relative_velocity, heading_rad, committed,
             robot_touch_tick, bilateral_ticks, scored, fell, valid):
        """Return per-lane increments for the base catch_v2 training reward.

        Positions share the pitch frame (+X toward shooter). robot_touch_tick
        latches the first robot contact. bilateral_ticks must be the *current*
        uninterrupted 500 Hz force-bearing streak, never the historical peak.
        """
        # Rotate both offsets into the same heading, preserving FL/FR order.
        # The worse toe limits the entire score, even if the midpoint is ideal.
        x, y, z = (feet - ball[:, None]).unbind(-1)
        c, s = heading_rad.cos()[:, None], heading_rad.sin()[:, None]
        forward, lateral = c * x + s * y, c * y - s * x
        error2 = forward.square() + (lateral - self._target_y).square() + z.square()
        worst = error2.amax(-1)
        side = torch.minimum(lateral[:, 0], -lateral[:, 1])
        bracket = (side / (CAPTURE.target_gap_m * .25)).clamp(0., 1.)
        geometry = bracket * (1. - worst / CAPTURE.toe_tolerance_m ** 2).clamp_min(0.).square()

        speed = ball_relative_velocity.norm(dim=-1)
        active = (valid & committed & ~fell & ~scored & (ball[:, 0] >= BALL.radius)
                  & worst.isfinite() & speed.isfinite())
        touched = robot_touch_tick > 0
        arriving = (ball_relative_velocity[:, 0] < -CAPTURE.retained_speed_mps) & ~touched
        # Freeze the last pre-impact speed at first touch. Waiting or an
        # already-passive contact cannot establish an approach after the fact.
        before = torch.where(arriving, speed, 0.)
        self._incoming.copy_(torch.where(touched, self._incoming, before).masked_fill(~active, 0.))
        # Allow the trailing toe to improve the bracket for five controls
        # after first impact, before bilateral force is available.
        self._since_touch.add_(touched)
        impact = touched & (self._incoming > 0)
        follow = impact & (self._since_touch <= CAPTURE.follow_through_steps)
        paired = impact & (bilateral_ticks > 0)

        # A fast rebound shouldn't earn full braking credit from a high initial
        # speed. Require both a relative reduction and a low residual speed.
        scale = CAPTURE.reduction_scale_mps
        needed = (self._incoming - CAPTURE.retained_speed_mps).clamp_min(scale)
        reduction = ((self._incoming - speed) / needed).clamp(0., 1.)
        residual = (speed - CAPTURE.retained_speed_mps).clamp_min(0.) / scale
        braking = reduction / (1. + residual.square())
        duration = (bilateral_ticks / CAPTURE.sustained_ticks).clamp(0., 1.).sqrt()
        contact = CAPTURE.braking_gain * braking + CAPTURE.duration_gain * duration * (.25 + .75 * braking)
        score = geometry * (CAPTURE.geometry_gain + torch.where(paired, contact, 0.))
        score.masked_fill_(~(active & (arriving | follow | paired)), 0.)

        # One joint peak keeps geometry, speed and contact simultaneous.
        delta = (score - self._best).clamp_min(0.)
        self._best.copy_(torch.maximum(self._best, score))
        return delta
