"""T1 bounded actions and weight conversion for RSL-RL's native MLP models."""

from __future__ import annotations

from collections.abc import Mapping
from math import log
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from rsl_rl.modules.distribution import GaussianDistribution

if TYPE_CHECKING:
    from rsl_rl.runners import OnPolicyRunner


class SquashedGaussianDistribution(GaussianDistribution):
    """A diagonal Gaussian transformed by tanh for RSL-RL's bounded action buffer.

    The rollout buffer stores the executed action. Finite-precision saturation
    loses the pre-tanh value, so samples are censored at the largest
    representable action below one. At either endpoint the likelihood is the
    Gaussian tail mass. Interior actions use the continuous transformed density.
    """

    @staticmethod
    def _edge(value: Tensor) -> float:
        return 1.0 - torch.finfo(value.dtype).eps / 2.0

    def _squash_sample(self, latent: Tensor) -> Tensor:
        edge = self._edge(latent)
        return latent.tanh().clamp(-edge, edge)

    def sample(self) -> Tensor:
        return self._squash_sample(super().sample())

    def deterministic_output(self, mlp_output: Tensor) -> Tensor:
        return mlp_output.tanh()

    def as_deterministic_output_module(self) -> nn.Module:
        return nn.Tanh()

    def init_mlp_weights(self, mlp: nn.Sequential) -> None:
        nn.init.orthogonal_(mlp[-1].weight, gain=0.01)
        nn.init.zeros_(mlp[-1].bias)

    def log_prob(self, outputs: Tensor) -> Tensor:
        edge = self._edge(outputs)
        latent = torch.atanh(outputs.clamp(-edge, edge))
        log_jacobian = 2.0 * (log(2.0) - latent - F.softplus(-2.0 * latent))
        density = self._distribution.log_prob(latent) - log_jacobian
        standardized = (latent - self.mean) / self.std
        density = torch.where(outputs == -edge, torch.special.log_ndtr(standardized), density)
        density = torch.where(outputs == edge, torch.special.log_ndtr(-standardized), density)
        return torch.where(outputs.abs() <= edge, density, -torch.inf).sum(dim=-1)

    @property
    def entropy(self) -> Tensor:
        """Estimate transformed entropy from a reparameterized sample."""
        return -self.log_prob(self._squash_sample(self._distribution.rsample()))


def _layer_keys(layers: tuple[tuple[str, str], ...]) -> dict[str, str]:
    return {f"{rsl}.{param}": f"{legacy}.{param}"
            for rsl, legacy in layers for param in ("weight", "bias")}


_ACTOR_KEYS = {"distribution.log_std_param": "log_std"} | _layer_keys((
    ("mlp.0", "actor.0"), ("mlp.2", "actor.2"), ("mlp.4", "actor.4"), ("mlp.6", "mean"),
))
_CRITIC_KEYS = _layer_keys((
    ("mlp.0", "critic.0.0"), ("mlp.2", "critic.0.2"), ("mlp.4", "critic.0.4"), ("mlp.6", "critic.1"),
))


def load_legacy_rsl_policy(runner: OnPolicyRunner, legacy_policy_state_dict: Mapping[str, Tensor]) -> None:
    """Load the actor, critic and raw log standard deviation from a T1 Policy.

    Older checkpoints use a different optimizer parameter layout. This transfer
    keeps the native runner's fresh optimizer, iteration and RNG state.
    """
    expected = {*_ACTOR_KEYS.values(), *_CRITIC_KEYS.values()}
    if set(legacy_policy_state_dict) != expected:
        raise ValueError("Expected weights from a legacy low-level T1 Policy")
    mapped = {
        "actor_state_dict": {key: legacy_policy_state_dict[legacy] for key, legacy in _ACTOR_KEYS.items()},
        "critic_state_dict": {key: legacy_policy_state_dict[legacy] for key, legacy in _CRITIC_KEYS.items()},
    }
    runner.alg.load(mapped, {"actor": True, "critic": True}, strict=True)


def rsl_policy_to_legacy_state_dict(actor: Mapping[str, Tensor], critic: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Convert native checkpoint weights for the existing T1 playback/evaluation Policy."""
    converted = {}
    for state, names in ((actor, _ACTOR_KEYS), (critic, _CRITIC_KEYS)):
        if set(state) != names.keys():
            raise ValueError("Expected native Shoumen T1 MLP weights without observation normalization")
        converted.update({legacy: state[key].detach().to(device="cpu", copy=True) for key, legacy in names.items()})
    return converted


def export_legacy_rsl_policy(runner: OnPolicyRunner) -> dict[str, Tensor]:
    """Export the current native runner's policy in the legacy T1 format."""
    native = runner.alg.save()
    return rsl_policy_to_legacy_state_dict(native["actor_state_dict"], native["critic_state_dict"])
