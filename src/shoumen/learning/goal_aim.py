"""Training-only supervision for the two goal180 key-position coefficients."""

from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F

from shoumen.learning import goal_curve
from shoumen.learning.front_pair import decode_midpoint_curves
from shoumen.learning.keeper_timing import KeeperTiming, timing_identity
from shoumen.learning.selection import SETTINGS, SelectionObjective
from shoumen.perception.relative_track import forecast_ready


AIM_WEIGHT = .010
LATENT_LIMIT = .99
HUBER_BETA = .2


def aim_identity(enabled, selection, interception, previous=None):
    old = previous["identity"].get("goal_aim") if previous is not None else None
    compatible = goal_curve.CURVE_PROFILE == "goal180" and selection is not None and interception is None
    if enabled is None:
        enabled = compatible if previous is None else old is not None
    profile = None
    if enabled:
        if not compatible:
            raise ValueError("--goal-aim requires goal180, selection and no --interception-reward")
        profile = dict(name="goal180-aim-v1", weight=AIM_WEIGHT, latent_limit=LATENT_LIMIT,
                       huber_beta=HUBER_BETA, timing=timing_identity(),
                       sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    if previous is not None and old != profile:
        raise ValueError("Different goal_aim on resume. Use --init-keeper-actor for a new objective.")
    return profile


class GoalAimObjective(SelectionObjective):
    """Match the selected skill's Y/Z forecast in the starting front-foot frame."""

    def __init__(self, device):
        if goal_curve.CURVE_PROFILE != "goal180":
            raise ValueError("Inverting key positions requires goal180 curves")
        super().__init__(device)
        self.timing = KeeperTiming(device)

    @torch.no_grad()
    def _aim(self, obs, actions):
        # Input rows have already passed the commit and PPO validity masks.
        skills = actions[:, 0].long()
        chosen = skills - 1
        rows = obs[:, :186].reshape(-1, 6, 31)
        xyz = rows[torch.arange(len(obs), device=obs.device), 3 + self.timing.slot[skills], :3]
        reliable, _, _ = self.timing._estimate(obs, actions)
        fit, _ = self._targets(obs)
        weight = fit.gather(1, chosen[:, None]).squeeze(1)
        # Exclude contradictory lateral forecasts, stale/receding tracks and
        # unreachable shots. Never teach the actor to saturate at the border.
        ys = rows[:, 3:, 1]
        conflict = ((ys.amin(1) < -SETTINGS.direction_deadband_m)
                    & (ys.amax(1) > SETTINGS.direction_deadband_m))
        low, high = self.low[chosen, 1:], self.high[chosen, 1:]
        yz = xyz[:, 1:]
        folded = torch.stack((yz[:, 0].abs(), yz[:, 1]), 1)
        inside = ((folded >= low) & (folded <= high)).all(1)
        keep = reliable & ~conflict & inside & (weight > 0)
        # Invert the goal180 map at the key time, not the physical P2 control point.
        unit = (folded - low) / (high - low)
        coeff = torch.stack((yz[:, 0].sign() * unit[:, 0], 2 * unit[:, 1] - 1), 1)
        return keep, coeff[keep], weight[keep], yz[keep]

    def auxiliary_loss(self, policy, obs, actions):
        base = super().auxiliary_loss(policy, obs, actions)
        commit = (actions[:, 0] != 0) & forecast_ready(obs)
        x = obs[commit]
        keep, coeff, weight, _ = self._aim(x, actions[commit])
        # PPO squashes the mean through tanh. Fit the inverse target so an old
        # saturated actor can still correct its amplitude on the new opening.
        target = coeff.clamp(-LATENT_LIMIT, LATENT_LIMIT).atanh()
        mean = policy.mean(policy.actor(x[keep]))[:, 4:6]
        loss = F.smooth_l1_loss(mean, target, reduction="none", beta=HUBER_BETA).sum(1)
        return base + AIM_WEIGHT * (weight * loss).sum() / max(len(x), 1)

    @torch.no_grad()
    def shape_rollout(self, rollout, diagnostics):
        super().shape_rollout(rollout, diagnostics)
        obs, actions, *_, valid = rollout
        commit = valid & (actions[..., 0] != 0) & forecast_ready(obs)
        sent = actions[commit]
        keep, _, _, yz = self._aim(obs[commit], sent)
        sent = sent[keep]
        skill = sent[:, 0].long()
        _, points = decode_midpoint_curves(
            skill, sent[:, 1:13].reshape(-1, 4, 3), sent.new_zeros((len(sent), 2, 3)), tables=self.timing.tables
        )
        key = (self.timing.weights[skill, :, None] * points).sum(1)
        error_cm = 100 * (key[:, 1:] - yz).abs()
        diagnostics["goal_aim"] = dict(
            commits=len(keep), usable=len(yz),
            command_vs_forecast_mae_cm=error_cm.mean(0).tolist() if len(yz) else None,
        )
