"""T1 50 Hz skill objective. Score detached measurements before reset."""

import json
from dataclasses import asdict, dataclass
from math import cos, radians

import torch

from shoumen.learning.bezier_reward import (
    ACTION_STEPS,
    ACTIVE,
    RECOVER,
    WAIT,
    BezierReward,
    BezierRewardConfig,
    bezier_distance_score,
)
from shoumen.learning.front_pair import ALIGNMENT_TOLERANCE_M, GAP_TOLERANCE_M
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, STAND
from shoumen.timing import CONTROL_HZ, PREPARATION_STEPS


@dataclass(frozen=True)
class GripSettings:
    # Times count completed control windows starting at 1. Per-window gains
    # use rates per simulated second so that 50 Hz keeps the old time budget.
    preparation_steps: int = PREPARATION_STEPS
    opening_steps: int = CONTROL_HZ // 10
    dive_opening_gain: float = 18.0 / CONTROL_HZ
    jump_opening_gain: float = 12.0 / CONTROL_HZ
    joint_key_bonus: float = 0.90
    jump_return_gain: float = 10.5 / CONTROL_HZ
    landing_steps: int = CONTROL_HZ // 2
    landing_gain_jump: float = 7.8 / CONTROL_HZ
    landing_gain_dive: float = 4.8 / CONTROL_HZ
    landing_gain_side: float = 2.4 / CONTROL_HZ
    steady_steps: int = 2 * CONTROL_HZ
    steady_gain: float = 1.2 / CONTROL_HZ
    late_steady_gain: float = 0.42 / CONTROL_HZ
    late_hold_gain: float = 0.24 / CONTROL_HZ
    # Provisional shaping scales for simulation, independent of the
    # acceptance thresholds and the actuator limits supplied by the model.
    ready_gain: float = 0.48 / CONTROL_HZ
    intercept_ready_bonus: float = 0.75
    ready_support_duty: float = 0.80
    ready_speed_xy_mps: float = 0.20
    ready_speed_z_mps: float = 0.15
    landing_settle_fraction: float = 0.40
    support_cost_fraction: float = 0.25
    speed_xy_cost_fraction: float = 0.15
    speed_z_cost_fraction: float = 0.10
    drive_move_cost: float = 0.60 / CONTROL_HZ
    drive_recovery_cost: float = 0.04 / CONTROL_HZ
    drive_cost_fraction: float = 0.15
    joint_scale_rad: float = 0.25
    height_scale_m: float = 0.055
    tilt_scale_rad: float = radians(12)
    angular_rate_scale: float = 1.5
    joint_rate_scale: float = 2.0
    target_rate_scale: float = 2.5
    heading_tolerance_rad: float = radians(30)
    stable_tail_steps: int = CONTROL_HZ
    stable_tail_bonus: float = 0.50
    heading_tail_bonus: float = 0.75
    # Shaping parameters, never acceptance thresholds or hardware limits.
    yaw_turn_rate: float = 1.5
    yaw_rate_scale: float = 1.5
    steering_fraction: float = 0.20
    slip_scale_mps: float = 0.25
    slip_cost: float = 0.75 / CONTROL_HZ
    streak_grace_ms: float = 4.0
    streak_full_ms: float = 20.0
    streak_cost_fraction: float = 0.12
    gap_bias_half_window: int = 2
    gap_bias_cost: float = 0.14
    fall_cost: float = 2.5
    self_contact_cost: float = 1.5
    lost_track_cost: float = 1.0


GRIP = GripSettings()
BASE = BezierRewardConfig()


def reward_settings():
    return json.loads(json.dumps({"base": asdict(BASE), "grip": asdict(GRIP)}))


def _near(error, scale):
    return (1 + (error / scale).square()).reciprocal()


@torch.no_grad()
def posture_terms(
    *, skill, rpy_delta, height_error, reference, omega, joint_error, loaded,
    joint_velocity=None, target_delta=None, up_z=None,
):
    """Score pre-reset measurements in [0,1], without changing the actor inputs.

    The joint rates and target changes are [B,12] in rad/s and rad/control.
    up_z is the world vertical component of the body up vector. Scalar pose
    checks without dynamics can omit the rates and assume a level initial base.
    """
    roll, pitch, yaw = rpy_delta.unbind(-1)
    yaw = torch.atan2(yaw.sin(), yaw.cos())
    facing = 0.7 * _near(yaw, GRIP.heading_tolerance_rad) + 0.15 * (1 + yaw.cos())
    # World vertical spin should settle near zero when aligned. Away from
    # zero prefer a moderate turn back, symmetrically for both directions.
    turn_error = omega[:, 2] + GRIP.yaw_turn_rate * yaw.sin()
    steering = _near(turn_error, GRIP.yaw_rate_scale)
    angular_speed = omega.norm(dim=-1)
    turn = _near(angular_speed, 5.0)
    upright = _near(torch.hypot(roll, pitch), radians(25))
    height = _near(height_error, 0.10)
    support = loaded.float().mean(-1)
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
        0.22 * upright + 0.18 * height + 0.20 * turn + 0.30 * facing + 0.10 * support
    )
    # The worst joint determines acceptance. Still reward progress on each
    # other joint while that same joint remains the limiting one.
    joint_scores = _near(joint_error, GRIP.joint_scale_rad)
    joint_mean, joint_worst = joint_scores.mean(-1), joint_scores.amin(-1)
    joint_return = 0.5 * (joint_mean + joint_worst)

    # Use the same absolute vertical as the recovery check. The half-score
    # lies at 12 degrees and does not depend on the robot's yaw.
    if up_z is None:
        up_z = roll.cos() * pitch.cos()
    level = (1 + (1 - up_z.clamp(-1, 1)) / (1 - cos(GRIP.tilt_scale_rad))).reciprocal()
    standing_height = _near(height_error, GRIP.height_scale_m)
    body = 0.25 * level + 0.20 * standing_height + 0.30 * support.square() + 0.25 * facing
    angular_still = _near(angular_speed, GRIP.angular_rate_scale)
    joint_still = (
        torch.ones_like(level) if joint_velocity is None
        else _near(joint_velocity, GRIP.joint_rate_scale).mean(-1)
    )
    target_still = (
        torch.ones_like(level) if target_delta is None
        else _near(target_delta, GRIP.target_rate_scale / CONTROL_HZ).mean(-1)
    )
    # Quiet motion matters most when the robot is actually upright. A
    # stationary crouch must not earn a separate bonus for being immobile.
    steady = body * (0.80 + 0.10 * angular_still + 0.05 * joint_still + 0.05 * target_still)
    return {
        "grip_air": in_flight,
        "grip_landing": landing,
        "grip_stance": steady,
        "grip_joint_return": joint_return,
        "grip_joint_mean": joint_mean,
        "grip_joint_worst": joint_worst,
        "grip_support": support,
        "grip_upright": level,
        "grip_height": standing_height,
        "grip_angular_still": angular_still,
        "grip_joint_still": joint_still,
        "grip_target_still": target_still,
        "grip_facing": yaw.abs() <= GRIP.heading_tolerance_rad,
        "grip_steering": steering,
        "grip_yaw_abs_rad": yaw.abs(),
    }


class GripRewardV2(BezierReward):
    """Score exactly one finished window at a time in train, CUDA and scalar eval."""

    def __init__(self, num_envs, device):
        super().__init__(num_envs, device, BASE)
        self._facing_streak = torch.zeros_like(self._action_windows)
        self._ready_streak = torch.zeros_like(self._action_windows)
        self._hit_pending = torch.zeros_like(self._action_valid)

    def reset(self, mask=None):
        super().reset(mask)
        if mask is None:
            self._facing_streak.zero_()
            self._ready_streak.zero_()
            self._hit_pending.zero_()
        else:
            self._facing_streak.masked_fill_(mask, 0)
            self._ready_streak.masked_fill_(mask, 0)
            self._hit_pending.masked_fill_(mask, False)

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
        opening = active & (age >= 1) & (age <= cfg.opening_steps)
        opening_gain = cfg.dive_opening_gain * (
            skill == DIVE
        ) + cfg.jump_opening_gain * (skill == JUMP)
        descending = active & (skill == JUMP) & (age > key)
        # A missed save still needs a safe landing. Reject partial or invalid
        # action histories, and keep tracking accuracy in the action reward.
        complete = self._action_valid & (self._action_windows == ACTION_STEPS)
        t = age - ACTION_STEPS
        recovery = live & (stage == RECOVER) & complete & (t >= 1)
        early = recovery & (t <= cfg.landing_steps)
        gain = torch.where(
            skill == JUMP,
            cfg.landing_gain_jump,
            torch.where(skill == DIVE, cfg.landing_gain_dive, cfg.landing_gain_side),
        )
        # Let the legs absorb the landing. Raise stance tracking over the
        # first 0.5 s and cross-fade to maintenance over the next 2 s.
        # Keep the same posture criteria throughout, including after step 125.
        ramp = (t / cfg.landing_steps).clamp(0, 1)
        tail = ((t - cfg.landing_steps) / cfg.steady_steps).clamp(0, 1)
        rate = cfg.steady_gain + tail * (cfg.late_steady_gain - cfg.steady_gain)
        dense = recovery * ramp * rate
        stance, joints = info["grip_stance"], info["grip_joint_return"]
        # The base scorer counts this sample below, then resets finished rows.
        # Retain a partial stand bonus even for a missed interception or turn.
        stable = info["recovered"] & recovery
        hold = stable & (self._recovery_streak >= BASE.stable_recovery_steps - 1)
        stand_held = truncated & stable & (self._recovery_streak >= cfg.stable_tail_steps - 1)
        self._facing_streak.add_(1).masked_fill_(~(stable & info["grip_facing"]), 0)
        facing_held = truncated & (self._facing_streak >= cfg.stable_tail_steps)

        # Reward-only measurements taken before automatic reset. The final
        # physics tick alone can miss a motor clip or intermittent support.
        saturation = info["grip_drive_saturation"].clamp(0, 1)
        overspeed = info["grip_drive_overspeed"].clamp(0, 1)
        duty = info["grip_support_duty"].clamp(0, 1)
        speed_xy = info["grip_base_speed_xy"]
        speed_z = info["grip_base_speed_z"].abs()
        ready = (
            stable & info["grip_facing"] & (duty >= cfg.ready_support_duty)
            & (speed_xy <= cfg.ready_speed_xy_mps) & (speed_z <= cfg.ready_speed_z_mps)
            & (saturation == 0) & (overspeed == 0)
        )
        # A broken streak immediately loses credit. Holding the full second
        # keeps the maximum rate, so restarting cannot farm a one-off bonus.
        self._ready_streak.add_(1).masked_fill_(~ready, 0)
        # Credit the first full second of quiet stance after a combined hit.
        # A miss still earns all ordinary recovery shaping. Never pay twice
        # for oscillating between support and loss of balance.
        self._hit_pending.logical_or_(at_key & pair_ok)
        intercept_ready = self._hit_pending & (self._ready_streak >= cfg.stable_tail_steps)
        self._hit_pending.masked_fill_(intercept_ready, False)
        ready_progress = (
            (self._ready_streak - BASE.stable_recovery_steps + 1)
            / (cfg.stable_tail_steps - BASE.stable_recovery_steps + 1)
        ).clamp(0, 1)

        # Preserve the entire intercept. During landing, introduce the cost
        # of missing contacts and moving the base gradually over half a second.
        landing = gain * info["grip_landing"] * early
        stance_bonus = dense * 0.20 * stance
        return_bonus = dense * joints * (0.20 + 0.60 * stance)
        posture = stance_bonus + return_bonus
        settle = posture + cfg.landing_settle_fraction * ramp * landing

        # age counts *finished* controls. The ten preparation samples run
        # from -9 to 0. Discount only a fraction of earned movement credit
        # plus a small floor (< 0.8 over the entire 10 s episode), keeping
        # a failed termination more expensive than avoiding all floor costs.
        preparing = live & (stage == WAIT) & (skill != STAND) & (age > -cfg.preparation_steps) & (age <= 0)
        drive_budget = (
            cfg.drive_move_cost * (preparing | active) + cfg.drive_recovery_cost * recovery
            + cfg.drive_cost_fraction * (BASE.active_step_gain * distance * active + landing + posture)
        )
        # The commanded opening/closing trajectory stays unchanged. Correct
        # the observed directional bias only within two controls of the key.
        key_weight = (1 - (age - key).abs() / (cfg.gap_bias_half_window + 1)).clamp_min(0)
        gap_delta = info["pair_gap_actual_m"] - info["pair_gap_target_m"]
        gap_bias = torch.where(skill == DIVE, gap_delta, -gap_delta).clamp_min(0)
        gap_window = active & ((skill == DIVE) | (skill == JUMP))

        # Keep pre-interception motion free. The slip signal averages ten
        # ticks including zero for unloaded feet, independent of foot roll.
        after_key = active & (age > key)
        if "grip_front_slip_mps" in info:
            slip = info["grip_front_slip_mps"]
            slip_cost = cfg.slip_cost * (after_key | early) * (1 - _near(slip, cfg.slip_scale_mps))
            longest = torch.maximum(info["grip_torque_streak_ms"], info["grip_speed_streak_ms"])
            span_ms = cfg.streak_full_ms - cfg.streak_grace_ms
            sustained = ((longest - cfg.streak_grace_ms) / span_ms).clamp(0, 1)
        else:
            # Kinematic adapters have no physics ticks. Native training
            # rejects missing measurements before this scorer runs.
            slip_cost = sustained = torch.zeros_like(error)
        # Steer once the interception has passed. Charge a fraction of
        # earned tracking/landing credit so failure cannot avoid a long debt.
        steering_budget = BASE.active_step_gain * distance * after_key + landing + posture
        stress_budget = BASE.active_step_gain * distance * active + landing + posture
        # Physical failure IDs are the native fall, self-contact, tracking
        # error. A numeric fault is rejected and never receives a penalty.
        failure = info["failure"]
        cost = (
            cfg.fall_cost * (failure == 1)
            + cfg.self_contact_cost * (failure == 2)
            + cfg.lost_track_cost * (failure == 3)
        )
        terms = {
            "grip_gap_bias_penalty": -cfg.gap_bias_cost * gap_window * key_weight * (
                1 - _near(gap_bias, GAP_TOLERANCE_M)
            ),
            "grip_slip_penalty": -slip_cost,
            "grip_steering_penalty": -cfg.steering_fraction * steering_budget * (1 - info["grip_steering"]),
            "grip_streak_penalty": -sustained * (cfg.streak_cost_fraction * stress_budget
                                                + 0.20 * cfg.drive_move_cost * preparing),
            "grip_opening_bonus": opening_gain * distance * opening,
            "grip_joint_key_bonus": cfg.joint_key_bonus * (at_key & pair_ok),
            "grip_air_bonus": cfg.jump_return_gain
            * distance
            * info["grip_air"]
            * descending,
            "grip_landing_bonus": landing,
            # 20% each for body and joints, 60% for their joint quality.
            # Neither a balanced crouch nor an unsupported nominal pose
            # can earn the full dense rate.
            "grip_stance_bonus": stance_bonus,
            "grip_return_bonus": return_bonus,
            "grip_support_penalty": -cfg.support_cost_fraction * settle * (1 - duty),
            "grip_speed_xy_penalty": -cfg.speed_xy_cost_fraction * settle * (
                1 - _near(speed_xy, cfg.ready_speed_xy_mps)
            ),
            "grip_speed_z_penalty": -cfg.speed_z_cost_fraction * settle * (
                1 - _near(speed_z, cfg.ready_speed_z_mps)
            ),
            # A single overloaded axis must still matter after averaging
            # over twelve leg joints and ten physics ticks.
            "grip_saturation_penalty": -0.5 * drive_budget * saturation.sqrt(),
            "grip_overspeed_penalty": -0.5 * drive_budget * overspeed.sqrt(),
            "grip_ready_bonus": cfg.ready_gain * ready_progress,
            "grip_intercept_ready_bonus": cfg.intercept_ready_bonus * intercept_ready,
            "grip_hold_bonus": cfg.late_hold_gain * hold * tail,
            "grip_tail_bonus": cfg.stable_tail_bonus * stand_held,
            "grip_heading_bonus": cfg.heading_tail_bonus * facing_held,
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
