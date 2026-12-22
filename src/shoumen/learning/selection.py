"""Training-only Keeper choices from the same pre-action forecasts as the actor."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from shoumen.learning.bezier import bezier
from shoumen.learning.front_pair import decode_midpoint_curve
from shoumen.learning.motion import SIDESTEP, DIVE, JUMP
from shoumen.perception.relative_memory import SKILL_KEY_STEPS
from shoumen.perception.relative_track import forecast_ready
from shoumen.timing import ACTION_STEPS, KEY_STEPS


@dataclass(frozen=True)
class SelectionSettings:
    # Tolerances outside the command envelope. A 10 Hz decision spans
    # substantially more ball travel along X than across the robot.
    longitudinal_m: float = .30
    lateral_m: float = .18
    vertical_m: float = .18
    min_fit: float = .20
    direction_deadband_m: float = .08
    skill_gain: float = .24
    direction_gain: float = .18
    target_temperature: float = .25
    direction_margin: float = .20
    skill_loss: float = .010
    direction_loss: float = .005


SETTINGS = SelectionSettings()
SKILLS = (SIDESTEP, DIVE, JUMP)
# The last three visual rows are ordered Jump, Sidestep, Dive.
ROWS = tuple(3 + SKILL_KEY_STEPS.index(KEY_STEPS[i]) for i in SKILLS)


def selection_identity(enabled, previous=None):
    """Opt in explicitly when changing the objective of an old checkpoint."""
    old = previous["identity"].get("selection_reward") if previous is not None else None
    if enabled is None:
        enabled = previous is None or old is not None
    current = None
    if enabled:
        current = dict(name="keeper-forecast-v1", **asdict(SETTINGS),
                       sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    if old is not None and old != current:
        raise ValueError("Different selection_reward on resume. Use --warm-start for a new objective.")
    return current


def _command_bounds():
    """Exact per-axis range of left command curves at each skill's key step.

    Quartic weights are nonnegative. P2.y must stay nonnegative to select
    left. Mirroring gives the same absolute lateral range on the right.
    These are command limits, not measured physical reach.
    """
    bounds = []
    for a in (-1., 1.):
        coeff = np.full(12, a)
        coeff[4] = max(a, 0.)
        row = []
        for skill in SKILLS:
            _, points = decode_midpoint_curve(skill, coeff, np.zeros((2, 3)))
            row.append(bezier(points, KEY_STEPS[skill] / ACTION_STEPS)[0])
        bounds.append(row)
    return np.array(bounds)


class SelectionObjective:
    """No simulator handles, privileged observations or extra policy parameters."""

    def __init__(self, device):
        self.low, self.high = torch.as_tensor(_command_bounds(), device=device, dtype=torch.float32)
        self.scale = self.low.new_tensor((SETTINGS.longitudinal_m, SETTINGS.lateral_m, SETTINGS.vertical_m))

    def _targets(self, obs):
        frames = obs[..., :186].unflatten(-1, (6, 31))
        forecasts = frames[..., ROWS, :4]
        xyz = forecasts[..., :3]
        ready = forecast_ready(obs) & (forecasts[..., 3] > .5).all(-1)
        # Do not extrapolate beyond the near plane used to train the GRU.
        x, y, z = xyz.unbind(-1)
        folded = torch.stack((x, y.abs(), z), -1)
        error = (folded - folded.clamp(self.low, self.high)) / self.scale
        fit = (-.5 * error.square().sum(-1)).exp()
        fit = ((fit - SETTINGS.min_fit) / (1 - SETTINGS.min_fit)).clamp_min(0.)
        fit = fit.masked_fill(~ready[..., None] | (x < -.07), 0.)
        # Suppress the sign target for central balls and conflicting horizons.
        dead = SETTINGS.direction_deadband_m
        side = (y > dead).all(-1).float() - (y < -dead).all(-1).float()
        return fit, side

    @torch.no_grad()
    def shape_rollout(self, rollout, diagnostics):
        obs, actions, _, _, _, _, rewards, _, _, valid = rollout
        # Each shot can commit once. Wait, locked skills and invalid rows earn zero.
        commit = valid & (actions[..., 0] != 0) & forecast_ready(obs)
        fit, side = self._targets(obs[commit])
        chosen = actions[..., 0][commit].long() - 1
        picked = fit.gather(1, chosen[:, None]).squeeze(1)
        sent = torch.where(actions[..., 5][commit] >= 0, 1., -1.)
        skill = SETTINGS.skill_gain * (picked - fit.mean(-1))
        direction = SETTINGS.direction_gain * picked * side * sent
        rewards[commit] += skill + direction

        best, preferred = fit.max(-1)
        scored = best > 0
        lateral = scored & (side != 0)
        denom = scored.sum().clamp_min(1)
        diagnostics["base_reward_mean"] = diagnostics["reward_mean"]
        diagnostics["reward_mean"] = float(rewards.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1))
        diagnostics["selection"] = dict(
            scored=int(scored.sum()), matched=int(((chosen == preferred) & scored).sum()),
            preferred_skills=torch.bincount(preferred[scored], minlength=3).tolist(),
            left_targets=int((lateral & (side > 0)).sum()), right_targets=int((lateral & (side < 0)).sum()),
            correct_left=int((lateral & (side > 0) & (sent > 0)).sum()),
            correct_right=int((lateral & (side < 0) & (sent < 0)).sum()),
            skill_reward=float(skill.sum() / denom), direction_reward=float(direction.sum() / denom),
        )

    def auxiliary_loss(self, policy, obs, actions):
        """Give unsampled skills a gradient even at a nearly deterministic jump policy."""
        # ppo_update has already removed all invalid transitions.
        commit = (actions[:, 0] != 0) & forecast_ready(obs)
        x = obs[commit]
        fit, side = self._targets(x)
        confidence = fit.amax(-1)
        features = policy.actor(x)
        # Conditional on acting. No target on WAIT, no changes to sampling or PPO likelihoods.
        logits = policy.skill_head(features)[:, 1:]
        target = (fit / SETTINGS.target_temperature).softmax(-1)
        skill = -(target * logits.log_softmax(-1)).sum(-1)
        # The second Bezier point's Y coefficient is continuous index 4 (action 5).
        # Stop pushing as soon as its sign has a small margin.
        margin = SETTINGS.direction_margin
        wrong = (margin - side * policy.mean(features)[:, 4]).relu()
        direction = F.smooth_l1_loss(wrong, torch.zeros_like(wrong), reduction="none", beta=margin)
        terms = SETTINGS.skill_loss * skill + SETTINGS.direction_loss * direction * side.abs()
        return (confidence * terms).sum() / max(len(x), 1)
