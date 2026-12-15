"""Simulation teacher features shared by training and paired distillation."""

import torch
from torch.nn.functional import one_hot

from shoumen.learning.front_pair import append_gap_observation
from shoumen.learning.observations import planner_observation
from shoumen.sim.low_level import ACTIVE_STEPS


def pack_teacher_observation(env, ball_history, valid):
    """Six paper frames, previous command, measured gap, velocity and FL/FR in G."""
    core = env.core
    phase = (core._frame - core._start).clamp(0, ACTIVE_STEPS).float() / ACTIVE_STEPS
    features = planner_observation(
        ball_history, valid, core._sensors[:, -6:, :12], core._sensors[:, -6:, 12:],
        core._targets[:, -6:], one_hot(core.skill_ids, 4).float(), env._coefficients, phase,
    )
    feet = core._local(env.body.feedback().toe_positions)
    gap = torch.linalg.vector_norm(feet[:, 0] - feet[:, 1], dim=1)
    velocity = (env.ball_velocity[:, None] @ env.body.axes).squeeze(1)
    return torch.cat((append_gap_observation(features, env._command_gap, gap), velocity, feet.flatten(1)), 1)
