"""Isaac Lab terms for 10 Hz decisions backed by frozen 30 Hz leg skills."""

import torch

from isaaclab.managers import (
    ActionTerm,
    ActionTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from isaaclab.utils.configclass import configclass

from shoumen.learning.motion import STAND
from shoumen.learning.planner import ACTION_DIM, CONTROLS_PER_STEP, INTERCEPT_VALID, OBS_DIM, PLANNER_HZ
from shoumen.sim.low_level import PHYSICS_HZ


TICKS_PER_DECISION = PHYSICS_HZ // PLANNER_HZ


class PlannerAction(ActionTerm):
    """Commit a planner action and advance the low-level clock from solver callbacks."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._raw_actions = torch.zeros((env.num_envs, ACTION_DIM), device=env.device)
        self._control = None

    @property
    def action_dim(self):
        return ACTION_DIM

    @property
    def raw_actions(self):
        return self._raw_actions

    @property
    def processed_actions(self):
        if self._control is None:
            return self._env.body.stance.expand(self._env.num_envs, -1)
        return self._control.filtered

    def reset(self, env_ids=None):
        rows = slice(None) if env_ids is None else env_ids
        self._raw_actions[rows] = 0

    def process_actions(self, actions):
        env = self._env
        self._raw_actions.copy_(actions)
        self.eligible, self.commit = env._submit(actions)
        self.reward = torch.zeros_like(env._command_gap)
        self.ended = torch.zeros_like(env.scored)
        self.fell = torch.zeros_like(self.ended)
        self.invalid = torch.zeros_like(self.ended)
        self.shot_ticks = torch.zeros_like(env.goal_tick)
        self.robot_ticks = torch.zeros_like(env.robot_touch_tick)
        self.front_ticks = torch.zeros_like(env.front_ball_touch_tick)
        self.dual_ticks = torch.zeros_like(env.max_bilateral_contact_ticks)
        self.contact = torch.zeros_like(env.front_ball_contact)
        self.held = torch.zeros_like(self.ended)
        self._ticks = 0
        self._controls = 0
        self._finalized = False
        self._begin_control()

    def _begin_control(self):
        self._control, self._bad_input, self._previous_midpoint = self._env._begin_control()
        self._window_ticks = 0

    def apply_actions(self):
        env = self._env
        # Isaac Lab calls this before each tick. At the next callback the
        # previous tick's Newton state and contact forces are ready to read.
        if self._window_ticks:
            env.on_physics_tick()
        if self._window_ticks == self._control.substeps:
            self._complete_control(acquire=False)
            self._begin_control()
        self._torque = env.body.control(self._control.filtered)
        self._window_ticks += 1
        self._ticks += 1

    def _complete_control(self, *, acquire):
        env = self._env
        reward, fell, held, invalid = env._finish_control(
            self._control, self._torque, self._bad_input, self._previous_midpoint, acquire=acquire,
        )
        self._controls += 1
        goal = env.scored
        outcome_cost = (env._shot_reward.outcome(goal, fell) if env.catching
                        else env.cfg.goal_penalty * goal + env.cfg.fall_penalty * fell)
        self.reward += torch.where(self.ended | invalid, 0., reward - outcome_cost)
        # Preserve evidence through the lane's first terminal control.
        live = ~self.ended
        self.shot_ticks = torch.where(live, env.goal_tick, self.shot_ticks)
        self.robot_ticks = torch.where(live, env.robot_touch_tick, self.robot_ticks)
        self.front_ticks = torch.where(live[:, None], env.front_ball_touch_tick, self.front_ticks)
        self.dual_ticks = torch.where(live, env.max_bilateral_contact_ticks, self.dual_ticks)
        self.contact = torch.where(live[:, None], env.front_ball_contact, self.contact)
        self.held = torch.where(live, held, self.held)
        self.fell |= live & fell
        self.invalid |= live & invalid
        self.ended |= goal | fell | invalid
        env._active_ball &= ~self.ended
        if invalid.any():
            # Park invalid lanes while the remaining control windows advance.
            bad_ids = invalid.nonzero(as_tuple=True)[0]
            env.body.reset(bad_ids)
            env.reset_ball(bad_ids)
            env.core._reset_episodes(invalid)

    def finish_decision(self):
        """Read the final solver tick and cache the transition before autoreset."""
        if self._finalized:
            return
        if (self._ticks != TICKS_PER_DECISION or self._controls != CONTROLS_PER_STEP - 1
                or self._window_ticks != self._control.substeps):
            raise RuntimeError("A planner decision must cover three controls and 100 Newton ticks")

        env = self._env
        env.on_physics_tick()
        self._complete_control(acquire=True)
        self.timeout = (env.episode_length_buf >= env.max_episode_length) & ~self.ended
        if env.catching:
            self.reward += env._shot_reward.terminal(self.held, self.timeout)
        self.reward.masked_fill_(self.invalid, 0.)
        self._capture_info()
        self._finalized = True

    def _capture_info(self):
        env = self._env
        terminal = env.observation_manager.compute_group("policy").masked_fill(self.invalid[:, None], 0.)
        done = self.ended | self.timeout
        goal = self.shot_ticks > 0
        touched = self.robot_ticks > 0
        metrics = {
            "visible_fraction": env._visible_history[:, -1].float().mean(),
            "committed_fraction": (env.core.skill_ids != STAND).float().mean(),
            "eligible_decisions": self.eligible.float().sum(),
            "new_commits": self.commit.float().sum(),
            "robot_contact_fraction": touched.float().mean(),
            "retained_fraction": self.held.float().mean(),
            "finished_shots": done.float().sum(),
            "finished_with_contact": (done & touched).float().sum(),
            "finished_with_front_contact": (done & (self.front_ticks > 0).any(1)).float().sum(),
            "finished_with_bilateral_contact": (done & (self.dual_ticks > 0)).float().sum(),
            "finished_retaining_ball": (self.timeout & self.held).float().sum(),
            "goals": goal.float().sum(),
            "falls": self.fell.float().sum(),
        }
        if env._track is not None:
            # Longer camera latency can deliver a frame in an earlier window.
            metrics["visible_fraction"] = env._visible_history[:, -CONTROLS_PER_STEP:].any(1).float().mean()
            metrics["intercept_prediction_fraction"] = terminal[:, INTERCEPT_VALID].mean()
        env.extras.update(
            terminal_observation=terminal,
            invalid_transition=self.invalid,
            goal_tick=self.shot_ticks,
            robot_touch_tick=self.robot_ticks,
            front_ball_touch_tick=self.front_ticks,
            max_bilateral_contact_ticks=self.dual_ticks,
            metrics=metrics,
            play=dict(skill_id=env.core.skill_ids.clone(), command_gap_m=env._command_gap.clone(),
                      actual_gap_m=terminal[:, -1], left_contact=self.contact[:, 0], right_contact=self.contact[:, 1],
                      held=self.held, scored=goal),
        )


def policy_observation(env):
    # The observation manager probes shapes before the initial reset.
    if not env.core._ready:
        return torch.zeros((env.num_envs, OBS_DIM), device=env.device)
    return env.policy_observation()


def shot_ended(env):
    action = env.action_manager.get_term("decision")
    action.finish_decision()
    return action.ended


def shot_timeout(env):
    action = env.action_manager.get_term("decision")
    action.finish_decision()
    return action.timeout


def shot_reward_rate(env):
    # RewardManager multiplies rates by the planner time step. These rewards
    # already sum all three controls and any terminal terms for this step.
    return env.action_manager.get_term("decision").reward / env.step_dt


@configclass
class PlannerActionsCfg:
    decision: ActionTermCfg = ActionTermCfg(class_type=PlannerAction, asset_name="robot")


@configclass
class PlannerPolicyCfg(ObservationGroupCfg):
    state: ObservationTermCfg = ObservationTermCfg(func=policy_observation)


@configclass
class PlannerObservationsCfg:
    policy: PlannerPolicyCfg = PlannerPolicyCfg()


@configclass
class PlannerRewardsCfg:
    shot: RewardTermCfg = RewardTermCfg(func=shot_reward_rate, weight=1.0)


@configclass
class PlannerTerminationsCfg:
    shot: TerminationTermCfg = TerminationTermCfg(func=shot_ended)
    timeout: TerminationTermCfg = TerminationTermCfg(func=shot_timeout, time_out=True)
