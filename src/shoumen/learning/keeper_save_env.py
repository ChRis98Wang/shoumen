"""Opt-in training hooks for native Keeper interception and recovery outcomes."""

import torch

from shoumen.learning.keeper_save import CONTACT_MS, KeeperSaveReward
from shoumen.learning.motion import STAND
from shoumen.timing import ACTIVE_STEPS, KEY_STEPS, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL


class SaveRewardMixin:
    """Keep the original environment and checkpoint fingerprints when disabled."""

    _save_reward = None
    _save_samples = None

    def enable_save_reward(self, mode):
        if self._save_reward is not None or getattr(self, "_capture_bonus", None) is not None:
            raise ValueError("Keeper save rewards must be enabled only once and without interception_reward")
        self._save_reward = KeeperSaveReward(self.num_envs, self.device, mode)
        self._save_total = torch.zeros(self.num_envs, 3, device=self.device)
        self._save_key = torch.tensor(KEY_STEPS, device=self.device)

    def set_save_progress(self, control_steps_per_env):
        self._save_reward.set_progress(control_steps_per_env)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self._save_reward is not None:
            self._save_reward.reset(env_ids)

    def _sample_save(self, initial=False):
        recording = self._save_samples
        reward = self._save_reward
        recording["ball"].append(self._previous_ball.clone())
        if reward.capture or reward.clearance:
            recording["velocity"].append(self.ball_velocity)
        if reward.timing or reward.capture:
            # Gather only two poses now. Rotate the collision offsets in
            # one batch below, with the same transforms as body.feedback().
            data = self.body.robot.data
            recording["toes"].append(data.body_link_pose_w.torch[:, self.body._toe_ids])
            if reward.capture and not initial:
                recording["rotation"].append(data.root_link_pose_w.torch[:, 3:].clone())
                recording["front"].append(self.front_ball_contact.any(1))
                recording["bilateral"].append(self.bilateral_contact_ticks.clone())

    def _record_pitch_tick(self):
        super()._record_pitch_tick()
        if self._save_samples is not None:
            self._sample_save()

    def _save_adjustment(self, samples, fell, invalid):
        core, body = self.core, self.body
        reward = self._save_reward
        if len(samples["ball"]) != PHYSICS_STEPS_PER_CONTROL + 1:
            raise RuntimeError("Incomplete native Keeper control window")
        feet = target = heading = None
        if reward.timing or reward.capture:
            poses = samples["toes"]
            centers = body._toe_centers.expand(*poses.shape[:-1], 3).reshape(-1, 3)
            offset = body._quat_apply(poses[..., 3:].reshape(-1, 4), centers)
            feet = poses[..., :3] + offset.reshape_as(poses[..., :3]) - self.scene.env_origins[:, None]
        if reward.capture:
            heading = body._euler(samples["rotation"].reshape(-1, 4))[2].reshape(-1, self.num_envs)
        if reward.timing:
            weights = core._weights[self._save_key[core.skill_ids], 0, None]
            local = (weights @ core._points).transpose(1, 2)
            target = (body.axes @ local).squeeze(2) + (body.origin - self.scene.env_origins)
        age = core._frame - core._start
        return reward.step(
            ball=samples["ball"], velocity=samples["velocity"], feet=feet, heading=heading,
            front_contact=samples["front"], bilateral=samples["bilateral"], tick=self._launch_ticks,
            touch_tick=self.robot_touch_tick, front_tick=self.front_ball_touch_tick, target=target,
            active=(age > 0) & (age <= ACTIVE_STEPS), committed=core.skill_ids != STAND,
            scored=self.scored, fell=fell, valid=self._active_ball & ~invalid,
        )

    def _run_control(self, acquire):
        if self._save_reward is None:
            return super()._run_control(acquire)
        samples = {name: [] for name in ("ball", "velocity", "toes", "rotation", "front", "bilateral")}
        self._save_samples = samples
        try:
            self._sample_save(initial=True)
            reward, fell, held, invalid = super()._run_control(acquire)
        finally:
            self._save_samples = None
        stacked = {k: torch.stack(v) if v else None for k, v in samples.items()}
        adjustment = self._save_adjustment(stacked, fell, invalid)
        self._save_total.add_(adjustment)
        reward = reward + adjustment.sum(-1)
        return reward, fell, held, invalid | ~reward.isfinite()

    @torch.no_grad()
    def step(self, action):
        if self._save_reward is None:
            return super().step(action)
        self._save_total.zero_()
        result = super().step(action)
        _, _, terminated, truncated, info = result
        valid = ~info["invalid_transition"]
        metrics = info["metrics"]
        totals = self._save_total.masked_fill(~valid[:, None], 0.).sum(0)
        for name, value in zip(("timing", "clearance", "capture"), totals, strict=True):
            metrics[f"save_{name}_sum"] = value
        metrics["save_reward_sum"] = totals.sum()
        if self._save_reward.capture:
            metrics["save_contact_target_ms"] = totals.new_tensor(self._save_reward.contact_ms)
        done = valid & (terminated | truncated)
        for ms in CONTACT_MS:
            enough = info["max_bilateral_contact_ticks"] >= PHYSICS_HZ * ms // 1000
            metrics[f"finished_bilateral_{ms}ms"] = (done & enough).float().sum()
        return result
