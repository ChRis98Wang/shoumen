"""Isaac Lab configuration for native RSL-RL PPO on the CUDA T1 task."""

from math import exp

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from shoumen.rsl_checkpoints import DEFAULT_SAVE_INTERVAL

from .shoumen_ppo_cfg import PpoConfig


def make_ppo_algorithm_cfg(config: PpoConfig) -> RslRlPpoAlgorithmCfg:
    """Map the shared PPO hyperparameters to RSL-RL."""
    if config.value_clip is not None and config.value_clip != config.clip:
        raise ValueError("RSL-RL uses the same clip threshold for the policy and clipped value loss")
    return RslRlPpoAlgorithmCfg(
        num_learning_epochs=config.epochs,
        num_mini_batches=config.minibatches,
        learning_rate=config.lr,
        schedule="fixed",
        gamma=config.gamma,
        lam=config.gae_lambda,
        entropy_coef=config.entropy,
        desired_kl=0.01,
        max_grad_norm=config.max_grad_norm,
        optimizer="adam",
        # The original value loss includes a factor of 0.5 before weighting.
        value_loss_coef=0.5 * config.value_coef,
        use_clipped_value_loss=config.value_clip is not None,
        clip_param=config.clip,
        normalize_advantage_per_mini_batch=False,
        use_mixed_precision=False,
    )


@configclass
class ShoumenRslRlPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3023
    save_interval = DEFAULT_SAVE_INTERVAL
    experiment_name = "shoumen_t1"
    init_at_random_ep_len = False
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            class_name="shoumen.learning.rsl_models:SquashedGaussianDistribution",
            init_std=exp(-0.5),
            std_type="log",
            std_range=(exp(-5.0), exp(2.0)),
        ),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False)
    algorithm = make_ppo_algorithm_cfg(PpoConfig())
