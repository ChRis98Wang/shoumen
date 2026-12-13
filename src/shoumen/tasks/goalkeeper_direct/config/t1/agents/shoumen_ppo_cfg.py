"""Optimizer settings shared by the local T1 skill and planner PPO trainers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PpoConfig:
    """Local training defaults. The paper gives no numerical PPO settings."""

    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    entropy: float = 0.005
    value_coef: float = 0.5
    value_clip: float | None = 0.2
    max_grad_norm: float = 0.5
