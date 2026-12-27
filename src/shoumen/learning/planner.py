"""Roll out one native goalkeeper planner and update only its high-level policy."""

import torch
from torch import Tensor, nn

from shoumen.learning.front_pair import GAP_DEFAULT_M, GAP_MAX_M, GAP_MIN_M
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, STAND
from shoumen.learning.policy import Policy, PpoConfig, compute_gae, ppo_update
from shoumen.learning.shot_reward import can_submit
from shoumen.tasks.goalkeeper_direct.config.t1 import PLANNER_TASK_ID as TASK_ID
from shoumen.ego_clock import CONTROLS_PER_STEP as CONTROLS_PER_STEP, PLANNER_HZ as PLANNER_HZ
from shoumen.timing import CONTROL_HZ


OBS_DIM = 205
CONTINUOUS_ACTION_DIM = 13
ACTION_DIM = 1 + CONTINUOUS_ACTION_DIM
SKILLS = {"all": (STAND, SIDESTEP, DIVE, JUMP), "jump": (STAND, JUMP),
          "jump-sidestep": (STAND, SIDESTEP, JUMP)}


INTERCEPT_VALID = 5 * 31 + 3
LAST_SKILL = 6 * 31


class EgoDepthPolicy(Policy):
    """Wait until an incoming ball has a causal crossing prediction."""

    conditional_command = True

    def _available_skills(self, obs):
        ready = (obs[..., INTERCEPT_VALID] > 0.5) & (obs[..., LAST_SKILL + STAND] > 0.5)
        waiting = torch.ones_like(ready)
        return self._skill_mask & torch.stack((waiting, ready, ready, ready), dim=-1)


class CatchPolicy(Policy):
    """The same causal mask is applied during action sampling and PPO replay."""

    conditional_command = True

    def _available_skills(self, obs):
        ready = can_submit(obs[..., 3:LAST_SKILL:31] > 0.5) & (obs[..., LAST_SKILL + STAND] > 0.5)
        return self._skill_mask & torch.stack((torch.ones_like(ready), ready, ready, ready), dim=-1)


def make_policy(allowed_skills, *, ego_depth: bool = False, catch: bool = False) -> Policy:
    if (ego_depth or catch) and STAND not in allowed_skills:
        raise ValueError("The head-depth planner must be allowed to wait")
    policy = EgoDepthPolicy if ego_depth else CatchPolicy if catch else Policy
    return policy(OBS_DIM, planner=True, allowed_skills=tuple(allowed_skills),
                  continuous_action_dim=CONTINUOUS_ACTION_DIM)


def policy_observation(observation: dict[str, Tensor], num_envs: int) -> Tensor:
    obs = observation["policy"]
    if obs.shape != (num_envs, OBS_DIM):
        raise ValueError(f"Expected policy observation [{num_envs}, {OBS_DIM}], received {tuple(obs.shape)}")
    return obs


@torch.no_grad()
def collect_rollout(env, policy: Policy, obs: Tensor, steps: int, generator: torch.Generator):
    """Return the next policy input, time-major PPO samples, and rollout diagnostics."""
    num_envs = obs.shape[0]
    shape = (steps, num_envs)
    observations = obs.new_empty((*shape, OBS_DIM))
    actions = obs.new_empty((*shape, ACTION_DIM))
    latents = obs.new_empty((*shape, CONTINUOUS_ACTION_DIM))
    log_probs, values, next_values, rewards = (obs.new_empty(shape) for _ in range(4))
    terminated, truncated = (obs.new_empty(shape, dtype=torch.bool) for _ in range(2))
    valid = torch.ones_like(terminated)
    metric_totals = {}

    for step in range(steps):
        observations[step].copy_(obs)
        actions[step], log_probs[step], values[step], latents[step] = policy.act_with_latent(
            obs, generator=generator,
        )
        next_observation, rewards[step], terminated[step], truncated[step], info = env.step(actions[step])
        if "invalid_transition" in info:
            valid[step] = ~info["invalid_transition"]
        obs = policy_observation(next_observation, num_envs)
        timeout = truncated[step] & ~terminated[step]
        successor = torch.where(timeout.unsqueeze(-1), info["terminal_observation"], obs)
        next_values[step] = policy.value(successor)
        for name, value in info.get("metrics", {}).items():
            if name not in metric_totals:
                metric_totals[name] = value.detach().clone()
            else:
                metric_totals[name].add_(value)

    diagnostics = {
        "reward_mean": (rewards.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)).item(),
        "terminated_episodes": (terminated & valid).sum().item(),
        "truncated_episodes": (truncated & ~terminated & valid).sum().item(),
        "valid_ppo_samples": int(valid.sum().item()), "invalid_transitions": int((~valid).sum().item()),
        "environment_metrics_mean": {name: (value / steps).item() for name, value in metric_totals.items()},
    }
    rollout = (observations, actions, log_probs, values, latents, next_values, rewards, terminated, truncated, valid)
    return obs, rollout, diagnostics


def update_policy(policy: Policy, optimizer, rollout, config: PpoConfig, generator: torch.Generator):
    observations, actions, log_probs, values, latents, next_values, rewards, terminated, truncated, valid = rollout
    if not valid.any():
        raise FloatingPointError("No valid physics transitions in this planner update")
    trace_end = truncated.clone()
    trace_end[:-1] |= ~valid[1:]
    advantages, returns = compute_gae(rewards, values, next_values, terminated | ~valid, trace_end,
                                      config.gamma, config.gae_lambda)
    return ppo_update(
        policy, optimizer, observations[valid], actions[valid], log_probs[valid], values[valid],
        advantages[valid], returns[valid], config, pre_tanh=latents[valid], generator=generator,
    )


class UpdateVerification:
    """Check the first PPO update against the actual optimizer and frozen actors."""

    def __init__(self, policy: Policy, low_level_actors: nn.ModuleList, optimizer) -> None:
        self.high = dict(policy.named_parameters())
        self.low = dict(low_level_actors.named_parameters())
        self.low_buffers = dict(low_level_actors.named_buffers())
        ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
        if set(ids) != {id(parameter) for parameter in self.high.values()} or len(ids) != len(self.high):
            raise RuntimeError("Planner optimizer must contain each high-level parameter exactly once")
        if not all(parameter.requires_grad for parameter in self.high.values()):
            raise RuntimeError("Planner optimizer contains a frozen high-level parameter")
        if not self.low or any(id(p) in ids or p.requires_grad or p.grad is not None for p in self.low.values()):
            raise RuntimeError("Low-level actors must be frozen, gradient-free and absent from the planner optimizer")
        self.before_high = {name: parameter.detach().clone() for name, parameter in self.high.items()}
        self.before_low = {name: parameter.detach().clone() for name, parameter in self.low.items()}
        self.before_low_buffers = {name: tensor.detach().clone() for name, tensor in self.low_buffers.items()}

    def verify(self) -> dict:
        if any(p.requires_grad or p.grad is not None or not torch.equal(p, self.before_low[name])
               for name, p in self.low.items()):
            raise RuntimeError("A frozen low-level actor parameter changed or received a gradient")
        if any(not torch.equal(buf, self.before_low_buffers[name]) for name, buf in self.low_buffers.items()):
            raise RuntimeError("A frozen low-level actor buffer changed")
        if any(p.grad is None or not bool(p.grad.isfinite().all()) for p in self.high.values()):
            raise RuntimeError("A high-level parameter has a missing or non-finite gradient")
        changed = {name for name, p in self.high.items() if not torch.equal(p, self.before_high[name])}
        if not any(name.startswith("actor.") for name in changed) or not any(name.startswith("critic.") for name in changed):
            raise RuntimeError("PPO did not update both the actor and the critic")
        return {"optimizer_parameter_tensors": len(self.high), "low_level_parameter_tensors": len(self.low),
                "low_level_frozen_and_unchanged": True, "finite_high_level_gradients": True,
                "updated_parameters": sorted(changed),
                "gap_mean_head_updated": not torch.equal(self.high["mean.weight"][-1], self.before_high["mean.weight"][-1]),
                "gap_log_std_updated": not torch.equal(self.high["log_std"][-1], self.before_high["log_std"][-1])}


@torch.no_grad()
def demo_action(obs: Tensor, allowed_skills: tuple[int, ...], *, ego_depth: bool = False) -> Tensor:
    """Choose a save attempt from visible, approaching ball history for live preview."""
    frames = obs[:, :186].reshape(-1, 6, 31)
    if ego_depth:
        y, z, eta, valid = frames[:, -1, :4].unbind(1)
        ready = (valid > 0.5) & (obs[:, LAST_SKILL + STAND] > 0.5)
        return _demo_intercept(obs, allowed_skills, y, z, ready & (eta >= 0.05) & (eta <= 0.35))
    history = frames[:, :, :3]
    visible = frames[:, :, 3] > 0.5
    frame_indices = torch.arange(6, device=obs.device)
    oldest = torch.where(visible, frame_indices, 5).amin(dim=-1)
    newest = torch.where(visible, frame_indices, 0).amax(dim=-1)
    rows = torch.arange(obs.shape[0], device=obs.device)
    last = history[rows, newest]
    velocity = CONTROL_HZ * (last - history[rows, oldest]) / (newest - oldest).clamp_min(1).unsqueeze(-1)
    toward_goal = -velocity[:, 0]
    # Project to a plane in front of the robot. The allowance includes delayed perception.
    until_intercept = (last[:, 0] - 0.40) / toward_goal.clamp_min(0.1)
    intercept = last + until_intercept.unsqueeze(-1) * velocity
    act = ((newest > oldest) & (newest >= 4) & (toward_goal > 0.2)
           & (until_intercept >= 0.05) & (until_intercept <= 0.43))

    return _demo_intercept(obs, allowed_skills, intercept[:, 1], intercept[:, 2], act)


def _demo_intercept(obs, allowed_skills, lateral, height, act):
    skill = torch.full_like(lateral, JUMP, dtype=torch.long)
    if SIDESTEP in allowed_skills:
        skill = torch.where((height < 0.4) & (lateral.abs() > 0.20), SIDESTEP, skill)
    if DIVE in allowed_skills:
        skill = torch.where(lateral.abs() > 0.55, DIVE, skill)
    action = obs.new_zeros((obs.shape[0], ACTION_DIM))
    action[:, 0] = torch.where(act, skill, STAND)
    action[:, 5] = torch.where(act, (lateral * 1.5).clamp(-1, 1), 0)  # P2 y selects mirroring.
    action[:, -1] = 2 * (GAP_DEFAULT_M - GAP_MIN_M) / (GAP_MAX_M - GAP_MIN_M) - 1
    return action
