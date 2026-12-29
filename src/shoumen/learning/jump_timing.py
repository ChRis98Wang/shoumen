"""Causal 50 Hz high-ball supervision, including decisions that still chose WAIT."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from shoumen.learning.goal_aim import AIM_WEIGHT, HUBER_BETA, LATENT_LIMIT, GoalAimObjective
from shoumen.learning.motion import DIVE, JUMP, STAND
from shoumen.learning.save_objective import AIM
from shoumen.learning.selection import SETTINGS
from shoumen.perception.relative_track import forecast_ready
from shoumen.soccer.shooting import GRAVITY
from shoumen.timing import CONTROL_HZ


@dataclass(frozen=True)
class JumpWindow:
    lead_s: float = -AIM.target_s
    lookahead_s: float = .100
    late_limit_s: float = .040
    above_dive_m: float = .040
    skill_weight: float = .015


WINDOW = JumpWindow()


class JumpTimingObjective(GoalAimObjective):
    """Learn when to commit without forcing a skill or changing PPO likelihoods."""

    @torch.no_grad()
    def _window(self, obs, mean):
        # Evaluate the actor's deterministic Jump X even when it sampled WAIT.
        # Stop gradients through the deadline. SaveTiming scores sampled X.
        jump = obs.new_zeros((len(obs), 14))
        jump[:, 0] = JUMP
        jump[:, 1:13] = mean[:, :12].tanh()
        reliable, signed, _ = self.timing._estimate(obs, jump)
        # Forecast timestamps already include exposure age and skill preparation.
        # tau is the remaining time to crossing *from* the Jump key, not from now.
        tau = -signed
        f = obs[:, :186].reshape(-1, 6, 31)[:, 3:, :3]
        span = self.timing.horizons[-1] - self.timing.horizons[0]
        vy, vz = ((f[:, -1, 1:] - f[:, 0, 1:]) / span).unbind(1)
        y = f[:, 0, 1] + vy * tau
        z = f[:, 0, 2] + tau * (vz + .5 * GRAVITY * (span - tau))
        dead = SETTINGS.direction_deadband_m
        lateral = torch.cat((f[:, :, 1], y[:, None]), 1)
        conflict = (lateral.amin(1) < -dead) & (lateral.amax(1) > dead)
        low, high = self.low[JUMP - 1], self.high[JUMP - 1]
        use = (forecast_ready(obs) & reliable & ~conflict
               & (tau <= WINDOW.lookahead_s + 1e-6) & (tau >= -WINDOW.late_limit_s - 1e-6)
               & (y.abs() <= high[1]) & (z >= self.high[DIVE - 1, 2] + WINDOW.above_dive_m)
               & (z <= high[2]))
        # At the half-tick boundary prefer the earlier key. Never penalize a
        # late first sighting by requesting another wait.
        due = tau <= WINDOW.lead_s + .5 / CONTROL_HZ + 1e-6
        yz = torch.stack((y / high[1], 2 * (z - low[2]) / (high[2] - low[2]) - 1), 1)
        return use, due, yz, tau

    def auxiliary_loss(self, policy, obs, actions):
        ready = forecast_ready(obs)
        x = obs[ready]
        features = policy.actor(x)
        mean = policy.mean(features)
        use, due, yz, tau = self._window(x, mean)
        # Do not ask a mistaken Dive to match its own low target as well.
        base = super().auxiliary_loss(policy, x[~use], actions[ready][~use])
        logits = policy.skill_head(features[use]).masked_fill(~policy._skill_mask, -torch.inf)
        fire = due[use]
        target = torch.where(fire, JUMP, STAND)
        loss = F.cross_entropy(logits, target, reduction="none")
        # Keep the strongest gradient at the decision boundary. Do not turn
        # a long track or several late decisions into many equal positives.
        weight = (1 + ((tau[use] - WINDOW.lead_s) / AIM.sigma_s).square()).reciprocal()
        timing = WINDOW.skill_weight * (loss * weight).sum()
        latent = yz[use & due].clamp(-LATENT_LIMIT, LATENT_LIMIT).atanh()
        reach = F.smooth_l1_loss(mean[use & due, 4:6], latent, reduction="none", beta=HUBER_BETA).sum(1)
        return base + (timing + AIM_WEIGHT * (reach * weight[fire]).sum()) / max(len(fire), 1)

    @torch.no_grad()
    def shape_rollout(self, rollout, diagnostics, *, policy):
        super().shape_rollout(rollout, diagnostics)
        obs, actions, *_, valid = rollout
        ready = valid & forecast_ready(obs)
        x = obs[ready]
        use, due, _, _ = self._window(x, policy.mean(policy.actor(x)))
        choice = actions[..., 0][ready]
        counts = torch.stack((use & ~due, use & ~due & (choice != STAND), use & due,
                              use & due & (choice == STAND), use & due & (choice == JUMP))).sum(1)
        diagnostics["jump_timing"] = dict(zip(
            ("early_frames", "early_commits", "due_frames", "due_waits", "due_jumps"), counts.tolist()
        ))
