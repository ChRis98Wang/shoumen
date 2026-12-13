"""Bézier tracking reward for the T1 low-level training ablation."""

from dataclasses import dataclass
from math import isclose, isfinite

import torch
from torch import Tensor


CONTROL_HZ = 30
ACTION_STEPS = 15
WAIT, ACTIVE, RECOVER = range(3)
# One-based ends of the video_v1 interception windows by skill ID.
KEY_STEPS = (0, 8, 9, 7)


@dataclass(frozen=True)
class BezierRewardConfig:
    """T1 engineering settings for 30 Hz control and a 0.5 s action window.

    The distance score mixes a reciprocal quadratic tail, a reciprocal
    quartic focused near 10 cm, and credit for meeting the inclusive 10 cm
    target. Key and P4 gains apply at their prescribed windows. A completed
    action earns a further gain based on its worst window and all-window hit.

    Recovery quality blends key, mean, P4 and worst-window distance scores.
    Squaring the blend and applying the key miss multiplier makes accurate
    interception matter even after landing. Improving the best blend of
    standing imitation and tracking above its first recovery value earns at
    most 0.60 with the defaults. Verified recovery needs three consecutive
    true standing windows. It pays up to 1.50 across 15 windows and 0.75 each
    for the first verified stand and a verified clean timeout. The default
    recovery budget is at most 3.60 per episode. Waiting pays zero.
    """

    tolerance_m: float = 0.10
    wide_error_scale_m: float = 0.22
    tight_error_scale_m: float = 0.10
    distance_weights: tuple[float, float, float] = (0.50, 0.30, 0.20)
    active_pose_weights: tuple[float, float, float] = (0.10, 0.08, 0.05)
    key_bonus: float = 2.00
    p4_bonus: float = 0.90
    whole_curve_bonus: float = 0.80
    all_windows_hit_weight: float = 0.35
    recovery_curve_weights: tuple[float, float, float, float] = (0.50, 0.30, 0.10, 0.10)
    recovery_key_miss_multiplier: float = 0.25
    recovery_improvement_weights: tuple[float, float] = (0.60, 0.40)
    recovery_improvement_gain: float = 0.60
    stable_recovery_steps: int = 3
    recovery_reward_steps: int = 15
    recovery_step_gain: float = 0.10
    recovery_pose_weights: tuple[float, float, float] = (0.65, 0.25, 0.10)
    first_recovery_bonus: float = 0.75
    final_recovery_bonus: float = 0.75

    def __post_init__(self):
        scales = (self.tolerance_m, self.wide_error_scale_m, self.tight_error_scale_m)
        if any(not isfinite(scale) or scale <= 0 for scale in scales):
            raise ValueError("Bézier error scales must be positive and finite")
        for name, size in (("distance_weights", 3), ("active_pose_weights", 3),
                           ("recovery_curve_weights", 4), ("recovery_improvement_weights", 2),
                           ("recovery_pose_weights", 3)):
            weights = getattr(self, name)
            if len(weights) != size or any(not isfinite(weight) or weight < 0 for weight in weights):
                raise ValueError(f"{name} must contain {size} finite nonnegative weights")
            if name != "active_pose_weights" and not isclose(sum(weights), 1.0, abs_tol=1e-9, rel_tol=0):
                raise ValueError(f"{name} must sum to one")
        gains = (self.key_bonus, self.p4_bonus, self.whole_curve_bonus, self.recovery_improvement_gain, self.recovery_step_gain,
                 self.first_recovery_bonus, self.final_recovery_bonus)
        if any(not isfinite(gain) or gain < 0 for gain in gains):
            raise ValueError("Bézier reward gains must be finite and nonnegative")
        if not 0 <= self.all_windows_hit_weight <= 1 or not 0 <= self.recovery_key_miss_multiplier <= 1:
            raise ValueError("Bézier hit weights and multipliers must be in [0, 1]")
        if any(type(steps) is not int or steps < 1 for steps in (self.stable_recovery_steps, self.recovery_reward_steps)):
            raise ValueError("Bézier recovery window counts must be positive integers")


def bezier_distance_score(error_m: Tensor, config: BezierRewardConfig = BezierRewardConfig()) -> Tensor:
    """Return a score in [0, 1] for each error, with zero credit for invalid distances."""
    valid = error_m.isfinite() & (error_m >= 0)
    error = error_m.masked_fill(~valid, 0)
    wide_weight, tight_weight, hit_weight = config.distance_weights
    wide = (1.0 + (error / config.wide_error_scale_m).square()).reciprocal()
    tight = (1.0 + (error / config.tight_error_scale_m).square().square()).reciprocal()
    score = wide_weight * wide + tight_weight * tight + hit_weight * (error <= config.tolerance_m)
    return score.masked_fill(~valid, 0)


class BezierReward:
    """Keep independent action and recovery statistics on the environment device."""

    def __init__(self, num_envs: int, device: torch.device | str, config: BezierRewardConfig | None = None):
        if num_envs < 1:
            raise ValueError("Bézier reward needs at least one environment")
        self.config = BezierRewardConfig() if config is None else config
        self._key_steps = torch.tensor(KEY_STEPS, device=device)
        self._action_windows = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._recovery_streak = torch.zeros_like(self._action_windows)
        self._rewarded_recovery = torch.zeros_like(self._action_windows)
        self._action_valid = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._all_hits = torch.ones_like(self._action_valid)
        self._key_hit = torch.zeros_like(self._action_valid)
        self._distance_sum = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self._key_score = torch.zeros_like(self._distance_sum)
        self._p4_score = torch.zeros_like(self._distance_sum)
        self._worst_score = torch.ones_like(self._distance_sum)
        self._best_recovery_pose = torch.full_like(self._distance_sum, -1)

    @torch.no_grad()
    def reset(self, mask: Tensor | None = None) -> None:
        """Clear all state, or only rows selected by the on-device boolean mask."""
        if mask is None:
            mask = torch.ones_like(self._action_valid)
        self._action_windows.masked_fill_(mask, 0)
        self._recovery_streak.masked_fill_(mask, 0)
        self._rewarded_recovery.masked_fill_(mask, 0)
        self._action_valid.masked_fill_(mask, True)
        self._all_hits.masked_fill_(mask, True)
        self._key_hit.masked_fill_(mask, False)
        self._distance_sum.masked_fill_(mask, 0)
        self._key_score.masked_fill_(mask, 0)
        self._p4_score.masked_fill_(mask, 0)
        self._worst_score.masked_fill_(mask, 1)
        self._best_recovery_pose.masked_fill_(mask, -1)

    @torch.no_grad()
    def step(
        self,
        *,
        stage: Tensor,
        tracking_error_m: Tensor,
        skill_id: Tensor,
        imitation: Tensor,
        smoothing: Tensor,
        tracking: Tensor,
        recovered: Tensor,
        done: Tensor,
        action_step: Tensor | None = None,
        terminated: Tensor | None = None,
        simulation_invalid: Tensor | None = None,
    ) -> Tensor:
        """Score pre-reset tensors of shape (num_envs,) and then clear done rows.

        Stage, skill ID, and action step are integers, and recovered, done,
        terminated, and simulation_invalid are booleans. Active windows are
        counted from one. An explicit action_step can verify that count.
        Missing or invalid active windows earn zero for that window and
        make the episode ineligible for whole-action and recovery credit.
        A true recovered signal has standing contacts, base height,
        uprightness and standing joint angles. Pass terminated separately
        so physically failed windows cannot earn recovery credit.
        """
        cfg = self.config
        active = stage == ACTIVE
        recovery = stage == RECOVER
        moving_skill = (skill_id >= 1) & (skill_id < len(KEY_STEPS))
        key_step = self._key_steps[skill_id.clamp(0, len(KEY_STEPS) - 1).long()]
        failed = torch.zeros_like(done) if terminated is None else terminated
        valid = (moving_skill & (tracking_error_m >= 0) & tracking_error_m.isfinite()
                 & imitation.isfinite() & smoothing.isfinite() & tracking.isfinite())
        if simulation_invalid is not None:
            valid &= ~simulation_invalid

        self._action_windows.add_(active)
        in_range = self._action_windows <= ACTION_STEPS
        if action_step is not None:
            in_range &= action_step == self._action_windows
        action_window = active & in_range & valid
        self._action_valid &= valid & (~active | action_window)
        self._action_valid &= ~recovery | (self._action_windows == ACTION_STEPS)

        distance = bezier_distance_score(tracking_error_m, cfg).masked_fill(~action_window, 0)
        hit = action_window & (tracking_error_m <= cfg.tolerance_m)
        key = active & (self._action_windows == key_step)
        p4 = active & (self._action_windows == ACTION_STEPS)
        self._distance_sum.add_(distance)
        self._all_hits &= ~active | hit
        self._key_score.copy_(torch.where(key, distance, self._key_score))
        self._key_hit |= key & hit
        self._p4_score.copy_(torch.where(p4, distance, self._p4_score))
        self._worst_score.copy_(torch.minimum(self._worst_score, torch.where(active, distance, 1.0)))

        pose = imitation.masked_fill(~valid, 0).clamp(0, 1)
        smooth = smoothing.masked_fill(~valid, 0).clamp(0, 1)
        tracking_score = tracking.masked_fill(~valid, 0).clamp(0, 1)
        pose_weight, smooth_weight, tracking_weight = cfg.active_pose_weights
        reward = distance * (1 + pose_weight * pose + smooth_weight * smooth
                             + tracking_weight * tracking_score)
        reward += cfg.key_bonus * distance * key + cfg.p4_bonus * distance * p4
        whole_action = p4 & self._action_valid & ~failed
        whole_quality = (1 - cfg.all_windows_hit_weight) * self._worst_score + cfg.all_windows_hit_weight * self._all_hits
        reward += cfg.whole_curve_bonus * whole_quality * whole_action

        eligible_recovery = recovery & valid & ~failed & self._action_valid & (self._action_windows == ACTION_STEPS)
        pose_weight, tracking_weight = cfg.recovery_improvement_weights
        recovery_pose = pose_weight * pose + tracking_weight * tracking_score
        next_best = torch.maximum(self._best_recovery_pose, recovery_pose)
        improvement = (next_best - self._best_recovery_pose).masked_fill(
            ~eligible_recovery | (self._best_recovery_pose < 0), 0,
        )
        self._best_recovery_pose.copy_(torch.where(eligible_recovery, next_best, self._best_recovery_pose))

        stable = eligible_recovery & recovered
        self._recovery_streak.add_(1).masked_fill_(~stable, 0)
        verified = self._recovery_streak >= cfg.stable_recovery_steps
        credited = verified & (self._rewarded_recovery < cfg.recovery_reward_steps)
        first_recovery = verified & (self._rewarded_recovery == 0)
        self._rewarded_recovery.add_(credited)

        key_weight, mean_weight, p4_weight, worst_weight = cfg.recovery_curve_weights
        recovery_quality = (key_weight * self._key_score + mean_weight * self._distance_sum / ACTION_STEPS
                            + p4_weight * self._p4_score + worst_weight * self._worst_score).square()
        recovery_quality *= torch.where(self._key_hit, 1.0, cfg.recovery_key_miss_multiplier)
        stand_weight, pose_weight, smooth_weight = cfg.recovery_pose_weights
        reward += recovery_quality * (
            cfg.recovery_improvement_gain * improvement
            + cfg.recovery_step_gain * (stand_weight + pose_weight * pose + smooth_weight * smooth) * credited
            + cfg.first_recovery_bonus * first_recovery + cfg.final_recovery_bonus * (verified & done)
        )
        self.reset(done | failed | (stage == WAIT))
        return reward


def apply_bezier_reward(rewarder: BezierReward, **fields: Tensor) -> Tensor:
    """Apply the T1 Bézier objective to one batch of finished control windows."""
    return rewarder.step(**fields)
