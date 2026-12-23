"""Opt-in training objective for the frozen 10/50/500 Hz Keeper stack."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import torch

from shoumen.learning.keeper_capture import KeeperCaptureReward, capture_identity
from shoumen.learning.keeper_timing import KeeperTiming, timing_identity
from shoumen.learning.motion import STAND
from shoumen.learning.planner import OBS_DIM
from shoumen.learning.selection import SelectionObjective
from shoumen.perception.relative_track import forecast_ready
from shoumen.timing import CONTROL_HZ, PHYSICS_HZ


def interception_identity(enabled, selection, previous=None):
    """A resume must keep the same complete training objective."""
    old = previous["identity"].get("interception_reward") if previous is not None else None
    if enabled is None:
        enabled = old is not None
    profile = None
    if enabled:
        if selection is None:
            raise ValueError("Interception requires selection_reward")
        profile = dict(name="keeper-interception-v1", timing=timing_identity(), capture=capture_identity(),
                       mirrored_selection=True, sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    if previous is not None and old != profile:
        raise ValueError("Different interception_reward on resume. Use --assets-from for a new training run.")
    return profile


@lru_cache(maxsize=8)
def _mirror_map(device, dtype):
    order = list(range(OBS_DIM))
    sign = [1] * OBS_DIM
    for row in range(6):
        start = row * 31
        if row != 2:  # Slot two stores exposure ages and a time gap, not XYZ.
            sign[start + 1] = -1
        for offset in (start + 4, start + 19):  # encoders and previous targets
            order[offset:offset+12] = [offset + i for i in (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)]
            sign[offset:offset+12] = [-1, 1, 1] * 4
        sign[start+16:start+19] = [-1, 1, -1]
    sign[191:202:3] = [-1] * 4
    return torch.tensor(order, device=device), torch.tensor(sign, device=device, dtype=dtype)


def mirror_observation(x):
    if x.shape[-1] != OBS_DIM:
        raise ValueError("Expected a 205-channel relative Keeper observation")
    order, sign = _mirror_map(x.device, x.dtype)
    return x.index_select(-1, order).mul_(sign)


class InterceptionObjective(SelectionObjective):
    def __init__(self, device):
        super().__init__(device)
        self.timing = KeeperTiming(device)

    def auxiliary_loss(self, policy, obs, actions):
        # Only the conditional auxiliary classifier and direction margin see
        # the paired views. Its action argument supplies just the commit mask.
        committed = (actions[:, 0] != STAND) & forecast_ready(obs)
        x, chosen = obs[committed], actions[committed]
        return super().auxiliary_loss(policy, torch.cat((x, mirror_observation(x))), torch.cat((chosen, chosen)))

    @torch.no_grad()
    def shape_rollout(self, rollout, diagnostics):
        super().shape_rollout(rollout, diagnostics)
        self.timing.shape_rollout(rollout, diagnostics)
        # Environment metrics contain sums over lanes averaged over time.
        total = diagnostics["environment_metrics_mean"]["capture_reward_sum"] * rollout[0].shape[0]
        diagnostics["capture_reward_mean"] = total / diagnostics["valid_ppo_samples"]
        diagnostics["base_reward_mean"] -= diagnostics["capture_reward_mean"]


class CaptureRewardMixin:
    """Observe physical outcomes only in training, outside both networks."""

    _capture_bonus = None

    def enable_capture_reward(self):
        self._capture_bonus = KeeperCaptureReward(self.num_envs, self.device)
        self._capture_total = torch.zeros(self.num_envs, device=self.device)
        self._previous_midpoint = self.front_foot_positions.mean(1)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self._capture_bonus is not None:
            self._capture_bonus.reset(env_ids)
            self._previous_midpoint[env_ids] = self.front_foot_positions[env_ids].mean(1)

    def _run_control(self, acquire):
        reward, fell, held, invalid = super()._run_control(acquire)
        if self._capture_bonus is None:
            return reward, fell, held, invalid
        feedback = self.body.feedback()
        feet = feedback.toe_positions - self.scene.env_origins[:, None]
        midpoint = feet.mean(1)
        velocity = (midpoint - self._previous_midpoint) * CONTROL_HZ
        self._previous_midpoint.copy_(midpoint)
        extra = self._capture_bonus.step(
            feet=feet, ball=self.ball_position, ball_relative_velocity=self.ball_velocity - velocity,
            heading_rad=feedback.rpy[:, 2], committed=self.core.skill_ids != STAND,
            robot_touch_tick=self.robot_touch_tick, bilateral_ticks=self.bilateral_contact_ticks,
            scored=self.scored, fell=fell, valid=self._active_ball & ~invalid,
        )
        self._capture_total.add_(extra)
        reward = reward + extra
        return reward, fell, held, invalid | ~reward.isfinite()

    @torch.no_grad()
    def step(self, action):
        if self._capture_bonus is None:
            return super().step(action)
        self._capture_total.zero_()
        result = super().step(action)
        _, _, terminated, truncated, info = result
        valid = ~info["invalid_transition"]
        metrics = info["metrics"]
        metrics["capture_reward_sum"] = self._capture_total.masked_fill(~valid, 0.).sum()
        done = valid & (terminated | truncated)
        for ms in (20, 50, 100):
            enough = info["max_bilateral_contact_ticks"] >= PHYSICS_HZ * ms // 1000
            metrics[f"finished_bilateral_{ms}ms"] = (done & enough).float().sum()
        return result
