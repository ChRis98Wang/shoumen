"""T1 grip_v2. Task rewards are batched, detached and measured before reset."""

import json
from dataclasses import asdict, dataclass
from math import radians

import torch

from shoumen.learning.bezier_reward import (
    ACTION_STEPS,
    ACTIVE,
    RECOVER,
    BezierReward,
    BezierRewardConfig,
    bezier_distance_score,
)
from shoumen.learning.front_pair import ALIGNMENT_TOLERANCE_M, GAP_TOLERANCE_M
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP


@dataclass(frozen=True)
class GripSettings:
    # T1 additions. Times are completed 30 Hz control windows, starting at 1.
    preparation_steps: int = 6
    dive_opening_gain: float = 0.60
    jump_opening_gain: float = 0.40
    joint_key_bonus: float = 0.90
    jump_return_gain: float = 0.35
    landing_steps: int = 15
    landing_gain_jump: float = 0.26
    landing_gain_dive: float = 0.16
    landing_gain_side: float = 0.08
    steady_steps: int = 60
    steady_gain: float = 0.04
    heading_tolerance_rad: float = radians(30)
    stable_tail_steps: int = 30
    stable_tail_bonus: float = 1.25
    fall_cost: float = 2.5
    self_contact_cost: float = 1.5
    lost_track_cost: float = 1.0


GRIP = GripSettings()
BASE = BezierRewardConfig(recovery_key_miss_multiplier=0.0)


def reward_settings():
    return json.loads(json.dumps({"base": asdict(BASE), "grip": asdict(GRIP)}))


def _near(error, scale):
    return (1 + (error / scale).square()).reciprocal()


@torch.no_grad()
def posture_terms(
    *, skill, rpy_delta, height_error, reference, omega, joint_error, loaded
):
    """Measure phase-relative jump return and absolute standing quality in [0,1]."""
    roll, pitch, yaw = rpy_delta.unbind(-1)
    yaw = torch.atan2(yaw.sin(), yaw.cos())
    facing = _near(yaw, GRIP.heading_tolerance_rad)
    turn = _near(omega.norm(dim=-1), 5.0)
    upright = _near(torch.hypot(roll, pitch), radians(25))
    height = _near(height_error, 0.10)
    support = loaded.float().mean(-1)
    knee = _near(joint_error.abs().amax(-1), 0.25)
    # During the jump, follow the reference pitch and height. Do not force
    # the robot flat at interception. Penalize spinning on the way down.
    in_flight = (
        0.30 * _near(pitch - reference[:, 2], radians(24))
        + 0.15 * _near(roll - reference[:, 1], radians(25))
        + 0.15 * _near(height_error - reference[:, 0], 0.12)
        + 0.20 * facing
        + 0.20 * turn
    )
    landing = (
        0.25 * upright + 0.20 * height + 0.25 * turn + 0.20 * facing + 0.10 * support
    )
    body = 0.30 * upright + 0.25 * height + 0.25 * support + 0.20 * turn
    joint_weight = torch.where(skill == SIDESTEP, 0.55, 0.25)
    steady = facing * (joint_weight * knee + (1 - joint_weight) * body)
    return {
        "grip_air": in_flight,
        "grip_landing": landing,
        "grip_stance": steady,
        "grip_facing": yaw.abs() <= GRIP.heading_tolerance_rad,
    }


class GripRewardV2(BezierReward):
    """Score exactly one finished window at a time in train, CUDA and scalar eval."""

    def __init__(self, num_envs, device):
        super().__init__(num_envs, device, BASE)
        self._facing_streak = torch.zeros_like(self._action_windows)

    def reset(self, mask=None):
        super().reset(mask)
        if mask is None:
            self._facing_streak.zero_()
        else:
            self._facing_streak.masked_fill_(mask, 0)

    @torch.no_grad()
    def score(self, info, skill, terminated, truncated, invalid):
        cfg = GRIP
        stage, age = info["stage"], info["grip_age"]
        error = info["tracking_error_m"]
        done = terminated | truncated
        live = ~invalid & ~terminated
        active = live & (stage == ACTIVE)
        key = self._key_steps[skill]
        at_key = active & (age == key) & (error <= BASE.tolerance_m)
        align = torch.where(skill == SIDESTEP, 0.09, ALIGNMENT_TOLERANCE_M)
        pair_ok = (
            (info["pair_gap_error_m"] <= GAP_TOLERANCE_M)
            & (info["pair_gap_misalignment_m"] <= align)
            & (info["pair_gap_signed_lateral_m"] > 0)
        )
        distance = bezier_distance_score(error, BASE)
        opening = active & (age >= 1) & (age <= 3)
        opening_gain = cfg.dive_opening_gain * (
            skill == DIVE
        ) + cfg.jump_opening_gain * (skill == JUMP)
        descending = active & (skill == JUMP) & (age > key)
        # Pre-step state still contains the completed action on the last
        # recovery frame. Super().step clears it on both types of done.
        recovery = live & (stage == RECOVER)
        complete = (
            self._action_valid & (self._action_windows == ACTION_STEPS) & self._key_hit
        )
        quality = (self._distance_sum / ACTION_STEPS).clamp(0, 1) * complete
        t = age - ACTION_STEPS
        early = recovery & (t >= 1) & (t <= cfg.landing_steps)
        late = (
            recovery
            & (t > cfg.landing_steps)
            & (t <= cfg.landing_steps + cfg.steady_steps)
        )
        gain = torch.where(
            skill == JUMP,
            cfg.landing_gain_jump,
            torch.where(skill == DIVE, cfg.landing_gain_dive, cfg.landing_gain_side),
        )
        stable = info["recovered"] & info["grip_facing"]
        self._facing_streak.add_(1).masked_fill_(~(stable & recovery & complete), 0)
        held = truncated & (self._facing_streak >= cfg.stable_tail_steps)
        # Physical failure IDs are the native fall, self-contact, tracking
        # error. A numeric fault is rejected and never receives a penalty.
        failure = info["failure"]
        cost = (
            cfg.fall_cost * (failure == 1)
            + cfg.self_contact_cost * (failure == 2)
            + cfg.lost_track_cost * (failure == 3)
        )
        terms = {
            "grip_opening_bonus": opening_gain * distance * opening,
            "grip_joint_key_bonus": cfg.joint_key_bonus * (at_key & pair_ok),
            "grip_air_bonus": cfg.jump_return_gain
            * distance
            * info["grip_air"]
            * descending,
            "grip_landing_bonus": quality * gain * info["grip_landing"] * early,
            "grip_stance_bonus": quality * cfg.steady_gain * info["grip_stance"] * late,
            "grip_tail_bonus": quality * cfg.stable_tail_bonus * held,
            "grip_failure_penalty": -cost * terminated,
        }
        base = super().step(
            stage=stage,
            tracking_error_m=error,
            skill_id=skill,
            imitation=info["imitation"],
            smoothing=info["smoothing"],
            tracking=info["tracking"],
            recovered=stable,
            done=done,
            terminated=terminated,
            action_step=age,
            simulation_invalid=invalid,
        )
        for value in terms.values():
            value.masked_fill_(invalid, 0.0)
        return (base + info["pair_gap_total"] + sum(terms.values())).masked_fill(
            invalid, 0.0
        ), terms


@torch.no_grad()
def score_window(rewarder, info, skill, terminated, truncated, invalid):
    """The train and evaluation adapters consume the same pre-reset signals."""
    if isinstance(rewarder, GripRewardV2):
        return rewarder.score(info, skill, terminated, truncated, invalid)
    reward = rewarder.step(
        stage=info["stage"],
        tracking_error_m=info["tracking_error_m"],
        skill_id=skill,
        imitation=info["imitation"],
        smoothing=info["smoothing"],
        tracking=info["tracking"],
        recovered=info["recovered"],
        done=terminated | truncated,
        terminated=terminated,
        simulation_invalid=invalid,
    )
    return reward + info.get("pair_gap_total", 0.0), {}
