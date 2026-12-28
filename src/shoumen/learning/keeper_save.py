"""Training-only, force- and trajectory-based Keeper reward increments.

Evaluate whole control windows in parallel. Each row in time is a native
physics sample, including the instants between two Planner decisions.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import torch

from shoumen.learning.front_pair import GAP_DEFAULT_M
from shoumen.learning.planner_catch import CATCH_MAX_RELATIVE_SPEED_MPS
from shoumen.learning.shot_reward import CATCH
from shoumen.soccer.shooting import BALL, GOAL_WIDTH
from shoumen.timing import PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL

SAVE_MODES = ("timing", "clearance", "capture", "timing-clearance", "combined")
CONTACT_MS = (4, 10, 20, 50, 100)


@dataclass(frozen=True)
class SaveSettings:
    timing_gain: float = .50
    foot_lead_s: float = .020
    time_scale_s: float = .040
    position_scale_m: float = .060
    front_gain: float = .30
    goal_cost: float = 4.
    clearance_delay_s: float = .150
    min_approach_mps: float = .5
    rebound_mps: float = .5
    safe_x_m: float = 1.
    safe_y_m: float = GOAL_WIDTH / 2 + BALL.radius
    reduction_gain: float = .5
    rebound_gain: float = 1.
    escape_gain: float = 1.5
    stage_controls: int = 30_000
    contact_gap_m: float = GAP_DEFAULT_M
    retained_speed_mps: float = CATCH_MAX_RELATIVE_SPEED_MPS
    geometry_gain: float = .25
    braking_gain: float = .35
    duration_gain: float = .55


SAVE = SaveSettings()


def save_identity(mode):
    if mode is None:
        return None
    if mode not in SAVE_MODES:
        raise ValueError(f"Unknown save reward {mode!r}")
    path = Path(__file__)
    digest = sha256(path.read_bytes())
    digest.update(path.with_name("keeper_save_env.py").read_bytes())
    return dict(name="keeper-save-v1", mode=mode, settings=asdict(SAVE),
                contact_ms=list(CONTACT_MS), physics_hz=PHYSICS_HZ, sha256=digest.hexdigest())


class KeeperSaveReward:
    """One first interception, one delayed clearance and one joint contact peak per shot."""

    def __init__(self, num_envs, device, mode):
        if mode not in SAVE_MODES:
            raise ValueError(f"Unknown save reward {mode!r}")
        self.timing = mode in ("timing", "timing-clearance", "combined")
        self.clearance = mode in ("clearance", "timing-clearance", "combined")
        self.capture = mode in ("capture", "combined")
        self._offsets = torch.arange(1 - PHYSICS_STEPS_PER_CONTROL, 1, device=device)[:, None]
        self._incoming = torch.zeros(num_envs, device=device)
        self._paid = torch.zeros_like(self._incoming)
        self._best = torch.zeros_like(self._incoming)
        self._arrival = torch.zeros_like(self._incoming, dtype=torch.long)
        self._intercepted = torch.zeros_like(self._incoming, dtype=torch.bool)
        self._toe_y = self._incoming.new_tensor((.5, -.5)) * SAVE.contact_gap_m
        self.set_progress(0)

    def set_progress(self, controls):
        if controls < 0:
            raise ValueError("Expected a non-negative per-lane control count")
        self.contact_ms = CONTACT_MS[min(int(controls) // SAVE.stage_controls, len(CONTACT_MS) - 1)]

    def reset(self, ids):
        for state in (self._incoming, self._paid, self._best, self._arrival, self._intercepted):
            state[ids] = 0

    def _timing(self, ticks, ball, midpoint, target, touch, active, safe):
        # Arrival means the measured midpoint first entered the commanded
        # 6 cm sphere during the active motion. Never pay again on a rebound.
        radius = SAVE.position_scale_m
        arrived = ((midpoint - target).square().sum(-1) <= radius**2) & active
        reached = torch.where(arrived, ticks, 0)
        first = reached.masked_fill(~arrived, torch.iinfo(ticks.dtype).max).amin(0)
        self._arrival.copy_(torch.where((self._arrival == 0) & arrived.any(0), first, self._arrival))
        crossed = (ball[:-1, :, 0] > target[:, 0]) & (ball[1:, :, 0] <= target[:, 0])
        # A successful deflection may prevent the ball ever reaching command X.
        event = (crossed | (ticks == touch)) & ~self._intercepted
        first_event = event & (event.long().cumsum(0) == 1)
        self._intercepted |= event.any(0)
        lead = (ticks - self._arrival) / PHYSICS_HZ
        dt = (lead - SAVE.foot_lead_s) / SAVE.time_scale_s
        dist2 = (midpoint - ball[1:]).square().sum(-1) / radius**2
        valid = (first_event & safe & active & (self._arrival > 0) & (lead >= 0)
                 & (dist2 <= 9.) & (ball[1:, :, 0] >= BALL.radius))
        score = SAVE.timing_gain * (-.5 * (dt.square() + dist2)).exp()
        return score.masked_fill(~valid, 0.).sum(0)

    def _clearance(self, ticks, ball, velocity, touch, front, safe, failed):
        # Use exactly one post-impact sample. Delaying the shot or touching
        # the ball again cannot restart the clock or improve this payment.
        at = ticks == touch + round(SAVE.clearance_delay_s * PHYSICS_HZ)
        x, y = ball[..., 0], ball[..., 1]
        vx, vy = velocity[..., 0], velocity[..., 1]
        reduction = (1. + vx / self._incoming.clamp_min(SAVE.min_approach_mps)).clamp(0., 1.)
        escaped = ((x > SAVE.safe_x_m) & (vx > 0)) | ((y.abs() > SAVE.safe_y_m) & (y * vy > 0))
        score = SAVE.reduction_gain * reduction + SAVE.rebound_gain * (vx >= SAVE.rebound_mps)
        score += SAVE.escape_gain * escaped
        paid = score.masked_fill(~(safe & at & (self._incoming > 0) & (x >= BALL.radius)), 0.).sum(0)
        self._paid.add_(paid)
        # Undo provisional clearance on a later failure. Match catch_v2's
        # single front-touch award and its fall-over-goal precedence.
        adjustment = (SAVE.front_gain - CATCH.front_gain) * (safe & (front >= ticks[0]) & (front <= ticks[-1]))
        return paid - self._paid * failed + adjustment

    def _capture(self, feet, midpoint, heading, ball, velocity, front, bilateral, safe):
        # Require simultaneous geometry, speed and *current* force-bearing
        # streak. A free-flight frame cannot inherit a previous 4 ms contact.
        dx, dy, dz = (feet - ball[..., None, :]).unbind(-1)
        c, s = heading.cos()[..., None], heading.sin()[..., None]
        lateral = c * dy - s * dx
        err2 = ((c * dx + s * dy).square() + (lateral - self._toe_y).square() + dz.square()).amax(-1)
        geometry = (-.5 * err2 / SAVE.position_scale_m**2).exp()
        ordered = (lateral[..., 0] > 0) & (lateral[..., 1] < 0)
        speed = (velocity - midpoint.diff(dim=0) * PHYSICS_HZ).norm(dim=-1)
        braking = (1. + (speed - SAVE.retained_speed_mps).clamp_min(0.).square()).reciprocal()
        required = self.contact_ms * PHYSICS_HZ // 1000
        duration = (bilateral / required).clamp(0., 1.)
        paired = SAVE.braking_gain * braking + SAVE.duration_gain * duration * (.25 + .75 * braking)
        score = geometry * (SAVE.geometry_gain + paired * (bilateral > 0))
        live = safe & front & ordered & (self._incoming > 0) & (ball[..., 0] >= BALL.radius)
        peak = score.masked_fill(~live, 0.).amax(0)
        delta = (peak - self._best).clamp_min(0.)
        self._best.copy_(torch.maximum(self._best, peak))
        return delta

    @torch.no_grad()
    def step(self, *, ball, velocity, feet, heading, front_contact, bilateral, tick, touch_tick,
             front_tick, target, active, committed, scored, fell, valid):
        """Return [lanes,3] timing, clearance and capture adjustments to catch_v2.

        Ball, velocity and toe positions have shape [ticks+1,lanes,...],
        including the previous control's last sample. Heading and contact
        evidence have one row per new tick. Tick numbers start at 1 on launch.
        All positions use the same pitch-local frame. Nothing goes into the
        observation or changes the catch/goal/termination tests.
        """
        ticks = tick + self._offsets
        failed = valid & (scored | fell)
        safe = valid & committed & ~failed
        result = ball.new_zeros((len(tick), 3))
        if self.timing or self.capture:
            midpoint = feet.mean(-2)
        if self.timing:
            result[:, 0] = self._timing(ticks, ball, midpoint[1:], target, touch_tick, active, safe)
        if self.clearance or self.capture:
            # Only an already committed attempt can own this first touch.
            # Read the *preceding* velocity, before the solver applied force.
            hit = (ticks == touch_tick) & (touch_tick > 0) & safe
            speed = -velocity[:-1, :, 0]
            incoming = speed.masked_fill(~(hit & (speed >= SAVE.min_approach_mps)), 0.).amax(0)
            self._incoming.copy_(torch.where(hit.any(0), incoming, self._incoming))
        if self.clearance:
            first = front_tick.masked_fill(front_tick == 0, torch.iinfo(front_tick.dtype).max).amin(1)
            result[:, 1] = self._clearance(ticks, ball[1:], velocity[1:], touch_tick, first, safe, failed)
            result[:, 1] -= (SAVE.goal_cost - CATCH.goal_cost) * (valid & scored & ~fell)
        if self.capture:
            result[:, 2] = self._capture(feet[1:], midpoint, heading, ball[1:], velocity[1:],
                                         front_contact, bilateral, safe)
        return result
