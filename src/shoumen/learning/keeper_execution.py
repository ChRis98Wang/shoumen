"""Training-only physical feedback for the Planner's single latched command."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import torch

from shoumen.ego_clock import PLANNER_HZ
from shoumen.learning.jump_timing import WINDOW
from shoumen.learning.motion import JUMP, STAND
from shoumen.soccer.shooting import BALL
from shoumen.timing import ACTIVE_STEPS, CONTROL_HZ, PHYSICS_HZ


@dataclass(frozen=True)
class ExecutionSettings:
    high_z_m: float = .75
    rise_m: float = .06
    reach_sigma_m: float = .14
    jump_bonus: float = .25
    reversal_deadband_rad: float = .005
    reversal_scale_rad: float = .04
    reversal_cost: float = .025
    max_roll_cost: float = .15


SETTINGS = ExecutionSettings()


def execution_identity(args, aim, previous=None):
    old = previous["identity"].get("keeper_execution") if previous is not None else None
    flags = {}
    for key in ("jump_timing", "steady_roll"):
        value = getattr(args, key, None)
        flags[key] = (old or {}).get(key, False) if value is None else value
    profile = None
    if any(flags.values()):
        if aim is None or PLANNER_HZ != CONTROL_HZ:
            raise ValueError("Jump timing and steady roll require 50 Hz decisions and --goal-aim")
        path = Path(__file__)
        digest = sha256(path.read_bytes())
        if flags["jump_timing"]:
            digest.update(path.with_name("jump_timing.py").read_bytes())
        profile = dict(name="keeper-execution-v1", **flags, settings=asdict(SETTINGS),
                       window=asdict(WINDOW) if flags["jump_timing"] else None, sha256=digest.hexdigest())
    if previous is not None and old != profile:
        raise ValueError("Different keeper_execution on resume. Initialize a new Planner run.")
    return profile


def ground_mask(body):
    # PlannerEnv already called NewtonFeedback.contacts() for this control.
    # Keep FL, FR, RL, RR, non-foot ground. Bit 5 is self-contact, not support.
    import warp as wp
    return wp.to_torch(body._contact_bits) & 31


def reversal_amplitude(history):
    """Smallest excursion of three consecutive alternating increments, per joint."""
    delta = history.diff(dim=1)
    alternating = (delta[:, 1:] * delta[:, :-1] < 0).all(1)
    return delta.abs().amin(1).masked_fill(~alternating, 0.)


class ExecutionReward:
    def __init__(self, count, device, *, jump_timing, steady_roll):
        self.jump_timing, self.steady_roll = jump_timing, steady_roll
        self.rolling = torch.zeros(count, device=device, dtype=torch.bool)
        self.in_air = torch.zeros_like(self.rolling)
        self.peak = torch.zeros(count, device=device)
        self.cost = torch.zeros_like(self.peak)
        self.history = torch.zeros(count, 7, 12, device=device)
        self.controls = torch.zeros(count, dtype=torch.long, device=device)

    def reset(self, ids, launch_z):
        # The sampler launches rollers at one ball radius, all lobs at >= 16 cm.
        self.rolling[ids] = (launch_z - BALL.radius).abs() < .005
        self.in_air[ids] = False
        self.peak[ids] = self.cost[ids] = 0.
        self.history[ids] = 0.
        self.controls[ids] = 0

    def jump(self, active, support, rise, ball, velocity, midpoint, untouched, failed):
        # Consecutive contact-free samples reject one-frame rear unweighting.
        # Pay only for reaching near an incoming high ball, never for flight alone.
        air = (support == 0) & active
        near = ball + WINDOW.lead_s * velocity - midpoint
        score = SETTINGS.jump_bonus * (-.5 * near.square().sum(1) / SETTINGS.reach_sigma_m**2).exp()
        keep = (air & self.in_air & (rise >= SETTINGS.rise_m) & ~self.rolling & untouched
                & (velocity[:, 0] < -.5) & (ball[:, 2] >= SETTINGS.high_z_m)
                & (ball[:, 0] >= midpoint[:, 0]) & ~failed)
        self.in_air.copy_(air)
        # Pay a single peak, and retract it on a later conceded goal or fall.
        peak = torch.maximum(self.peak, score.masked_fill(~keep, 0.)).masked_fill(failed, 0.)
        delta = peak - self.peak
        self.peak.copy_(peak)
        return delta

    def roll(self, active, q, target, tick, touch):
        self.history = torch.cat((self.history[:, 1:], torch.cat((q, target), 1)[:, None]), 1)
        self.controls = (self.controls + 1).masked_fill(~active, 0)
        # Look at 20 and 40 ms increments. Normal extension/retraction reverses
        # only once. Exclude any window overlapping first impact or recoil.
        amplitudes = []
        for stride in (1, 2):
            width = 3 * stride + 1
            clean = (touch == 0) | (tick - touch > width * (PHYSICS_HZ // CONTROL_HZ))
            amp = reversal_amplitude(self.history[:, -width::stride])
            valid = clean & (self.controls >= width)
            amplitudes.append(amp.masked_fill(~valid[:, None], 0.))
        size = (torch.maximum(*amplitudes) - SETTINGS.reversal_deadband_rad).relu() / SETTINGS.reversal_scale_rad
        severity = .7 * size[:, :6].amax(1) + .3 * size[:, 6:].amax(1)
        penalty = SETTINGS.reversal_cost * severity.clamp_max(1.)
        penalty = torch.minimum(penalty, (SETTINGS.max_roll_cost - self.cost).clamp_min(0.))
        penalty.masked_fill_(~self.rolling, 0.)
        self.cost.add_(penalty)
        return -penalty


class ExecutionRewardMixin:
    _execution = None

    def enable_execution_reward(self, profile):
        self._execution = ExecutionReward(self.num_envs, self.device, jump_timing=profile["jump_timing"],
                                          steady_roll=profile["steady_roll"])

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self._execution is not None:
            self._execution.reset(env_ids, self._previous_ball[env_ids, 2])

    def _run_control(self, acquire):
        reward, fell, held, invalid = super()._run_control(acquire)
        model = self._execution
        if model is None:
            return reward, fell, held, invalid
        core = self.core
        age = core._frame - core._start
        active = self._active_ball & ~invalid & (core.skill_ids != STAND) & (age <= ACTIVE_STEPS)
        if model.jump_timing:
            # Convert measured toe centres from the reset frame to pitch axes.
            midpoint = (self.body.axes @ core._actual_feet.mean(1).unsqueeze(2)).squeeze(2)
            midpoint += self.body.origin - self.scene.env_origins
            rise = self.body.robot.data.root_link_pose_w.torch[:, 2] - core._initial_height
            self._jump_delta = model.jump(
                active & (core.skill_ids == JUMP) & (age > 0), ground_mask(self.body), rise,
                self.ball_position, self.ball_velocity, midpoint, self.robot_touch_tick == 0, self.scored | fell,
            )
            reward = reward + self._jump_delta
        if model.steady_roll:
            # PreparedGripEnv has just copied the unnoised, leg-ordered feedback.
            self._roll_delta = model.roll(active, core._previous_q[:, :6], core._targets[:, -1, :6],
                                          self._launch_ticks, self.robot_touch_tick)
            reward = reward + self._roll_delta
        return reward, fell, held, invalid | ~reward.isfinite()

    def step(self, action):
        result = super().step(action)
        if self._execution is not None:
            # Exactly one control per decision for this profile.
            info = result[-1]
            for key in ("jump", "roll"):
                delta = getattr(self, f"_{key}_delta", None)
                if delta is not None:
                    info["metrics"][f"{key}_reward_sum"] = delta.masked_fill(info["invalid_transition"], 0.).sum()
        return result
