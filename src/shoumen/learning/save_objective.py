"""Opt-in Keeper shaping at submission. No simulator state enters the estimate."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import torch

from shoumen.learning.keeper_timing import KeeperTiming, timing_identity
from shoumen.perception.relative_track import forecast_ready
from shoumen.timing import CONTROL_HZ


@dataclass(frozen=True)
class AimTiming:
    target_s: float = -.020
    tolerance_s: float = .5 / CONTROL_HZ
    sigma_s: float = .040
    saturation_s: float = .20
    bonus: float = .50
    early_cost: float = .12
    late_cost: float = .40


AIM = AimTiming()


def objective_identity(mode, interception=None, previous=None):
    """Preserve the selected objective on restart, including its physics terms."""
    old = previous["identity"].get("save_reward") if previous is not None else None
    if mode is None and old is not None:
        mode = old["mode"]
    profile = None
    if mode is not None:
        if interception is not None:
            raise ValueError("Use only one of --save-reward and --interception-reward")
        from shoumen.learning.keeper_save import save_identity

        profile = dict(mode=mode, physics=save_identity(mode))
        if mode in ("timing", "timing-clearance", "combined"):
            profile["aim"] = dict(settings=asdict(AIM), estimator=timing_identity(),
                                  sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    if previous is not None and old != profile:
        raise ValueError("Different save_reward on resume. Start a new run with --warm-start.")
    return profile


class SaveTiming(KeeperTiming):
    """Charge for avoidable delay only after the policy could have committed."""

    _previous_wait = None

    def _wait_history(self, eligible, commit, done):
        # Preserve a known WAIT across rollout boundaries and temporary
        # occlusions, but never across a commitment, invalid row or autoreset.
        wait = eligible & ~commit & ~done
        event = wait | commit | done
        prior = self._previous_wait
        if prior is None:
            prior = torch.zeros_like(wait[:1])
        flags = torch.cat((prior, wait))
        steps = torch.arange(1, len(wait) + 1, device=wait.device)[:, None]
        indices = torch.where(event, steps, 0).cummax(0).values
        history = flags.gather(0, indices)
        self._previous_wait = history[-1:].clone()
        return torch.cat((prior, history[:-1]))

    @torch.no_grad()
    def shape_rollout(self, rollout, diagnostics):
        obs, actions, _, _, _, _, rewards, terminated, truncated, valid = rollout
        eligible = valid & forecast_ready(obs)
        commit = eligible & (actions[..., 0] != 0)
        waited = self._wait_history(eligible, commit, terminated | truncated | ~valid)
        reliable, signed, yz2 = self._estimate(obs[commit], actions[commit])
        offset = signed - AIM.target_s
        exempt = (offset > AIM.tolerance_s) & ~waited[commit]
        excess = (offset.abs() - AIM.tolerance_s) / (AIM.saturation_s - AIM.tolerance_s)
        cost = torch.where(offset < 0, AIM.early_cost, AIM.late_cost).masked_fill(exempt, 0.)
        bonus = AIM.bonus * (-.5 * ((offset / AIM.sigma_s).square() + yz2)).exp()
        delta = (bonus - cost * excess.clamp(0., 1.)).masked_fill(~reliable, 0.)
        rewards[commit] += delta

        diagnostics.setdefault("base_reward_mean", diagnostics["reward_mean"])
        diagnostics["reward_mean"] = float(rewards.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1))
        scored = signed[reliable]
        diagnostics["save_timing"] = dict(
            commits=len(signed), scored=len(scored), late_exempt=int((reliable & exempt).sum()),
            key_minus_estimate_ms=float(scored.mean() * 1000) if len(scored) else None,
            abs_error_ms=float(scored.abs().mean() * 1000) if len(scored) else None,
            reward=float(delta.sum() / len(scored)) if len(scored) else None,
        )
