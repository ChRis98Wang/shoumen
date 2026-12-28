"""Front-toe separation command and geometric reward for all three skills."""

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from shoumen.learning import goal_curve
from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, STAND, _CURVE_SCALE, curve_offsets
from shoumen.soccer.shooting import BALL
from shoumen.timing import ACTION_STEPS, CONTROL_HZ, KEY_STEPS


LEGACY_OBS_DIM = 436
GAP_OBS_DIM = LEGACY_OBS_DIM + 2
# Measurements refer to the collision centers of the FL and FR feet. The
# Primebot T1-V2 URDF places a radius-0.022 m, length-0.025 m cylinder at each
# toe. At the standing pose its half-length lies along the ball-closing axis.
GAP_MIN_M = 0.20
GAP_MAX_M = 0.30
GAP_DEFAULT_M = round(2 * BALL.radius + 0.025, 2)
GAP_OPEN_M = 0.36
GAP_STANDING_M = 0.3323
GAP_TOLERANCE_M = 0.035
ALIGNMENT_TOLERANCE_M = 0.055
# Finish opening ~167 ms before interception. Close over the final 100 ms.
OPEN_LEAD_STEPS = round(CONTROL_HZ / 6)
CLOSE_STEPS = CONTROL_HZ // 10
SIDESTEP_AFTER_STEPS = round(CONTROL_HZ / 30)
PAIR_REWARD_WEIGHTS = (13.5 / CONTROL_HZ, 19.5 / CONTROL_HZ, 30.0 / CONTROL_HZ)
PAIR_CAPTURE_SCALE_M = 0.15
# Quartic least-squares fit to the mean of both URDF toe centers in
# video_v1 sidestep poses, sampled uniformly over 301 phases. The axes have
# maximum fit errors 5.8, 6.1, and 16.2 mm before the floor bound.
_SIDESTEP_MIDPOINT_OFFSETS = (
    (0.0076, -0.0485, 0.0039), (0.0462, 0.1762, 0.1733),
    (0.0638, 0.2832, -0.0609), (0.016, 0.235, 0.0),
)


def decode_gap(action_last: Tensor | float) -> Tensor | float:
    """Map a normalized planner output to the commanded toe-center gap in metres."""
    action = action_last.clamp(-1, 1) if torch.is_tensor(action_last) else min(max(action_last, -1.0), 1.0)
    return GAP_MIN_M + (action + 1) * (GAP_MAX_M - GAP_MIN_M) / 2


def uses_front_pair(skill_id):
    return (skill_id >= SIDESTEP) & (skill_id <= JUMP)


def midpoint_curve_tables(like: Tensor, imitation_mode=KEEPER_V1) -> tuple[Tensor, ...]:
    """Return gather tables in skill ID order on the caller's device."""
    if imitation_mode not in (KEEPER_V1, VIDEO_V1):
        raise ValueError("Front midpoint sidestep requires calibrated T1 curve offsets")
    offsets = curve_offsets(imitation_mode)
    tables = (
        like.new_tensor((((0, 0, 0),) * 4, _SIDESTEP_MIDPOINT_OFFSETS, offsets[DIVE], offsets[JUMP])),
        like.new_tensor(((0, 0, 0), tuple(np.asarray(_CURVE_SCALE[SIDESTEP]) * 0.65),
                         _CURVE_SCALE[DIVE], _CURVE_SCALE[JUMP])),
    )
    if imitation_mode == KEEPER_V1 and goal_curve.CURVE_PROFILE == "goal180":
        return (*tables, goal_curve.key_table(like))
    return tables


def decode_midpoint_curves(skill_ids: Tensor, coefficients: Tensor, feet: Tensor, *,
                           imitation_mode=KEEPER_V1, tables=None) -> tuple[Tensor, Tensor]:
    """Decode batched normalized 4x3 coefficients at nominal FL/FR toe centers."""
    tables = midpoint_curve_tables(feet, imitation_mode) if tables is None else tables
    offsets, scale = tables[:2]
    anchor = feet.mean(dim=-2, keepdim=True)
    sides = 1 - 2 * (coefficients[:, 1, 1] < 0).long()
    sides = sides.masked_fill(skill_ids == STAND, 0)
    if len(tables) == 3:
        action = coefficients.clamp(-1, 1)
        x = offsets[skill_ids, :, 0] + action[..., 0] * scale[skill_ids, None, 0]
        yz = goal_curve.solve_yz(action, sides, tables[2][skill_ids])
        free = anchor + torch.cat((x.unsqueeze(-1), yz), dim=-1)
        return sides, torch.cat((anchor, free), dim=1)
    free = offsets[skill_ids]
    free[..., 1] *= sides[:, None]
    free = anchor + free + coefficients.clamp(-1, 1) * scale[skill_ids, None]
    floor_z = torch.maximum(free[..., 2], anchor[..., 2] - 0.005)
    return sides, torch.cat((anchor, torch.cat((free[..., :2], floor_z.unsqueeze(-1)), dim=-1)), dim=1)


def decode_midpoint_curve(skill, action12, nominal_feet, origin_xyz=None, *, imitation_mode=KEEPER_V1):
    """Scalar NumPy adapter for the batched midpoint-only curve decoder."""
    coefficients = torch.as_tensor(np.asarray(action12), dtype=torch.float64).reshape(1, 4, 3)
    feet = torch.as_tensor(np.asarray(nominal_feet), dtype=torch.float64).reshape(1, 2, 3)
    side, points = decode_midpoint_curves(
        torch.tensor([skill]), coefficients, feet, imitation_mode=imitation_mode,
    )
    points = points[0].numpy()
    return int(side.item()), points if origin_xyz is None else points + np.asarray(origin_xyz)


def append_gap_observation(observation: Tensor, command_gap_m: Tensor | float,
                           actual_gap_m: Tensor | float) -> Tensor:
    """Keep the original feature order, then append commanded and actual gap in metres."""
    shape = observation.shape[:-1]
    command = torch.as_tensor(command_gap_m, dtype=observation.dtype, device=observation.device)
    actual = torch.as_tensor(actual_gap_m, dtype=observation.dtype, device=observation.device)
    return torch.cat((observation, command.expand(shape).unsqueeze(-1), actual.expand(shape).unsqueeze(-1)), dim=-1)


def _key_step(ids):
    return torch.where(ids == SIDESTEP, KEY_STEPS[SIDESTEP],
                       torch.where(ids == DIVE, KEY_STEPS[DIVE], KEY_STEPS[JUMP]))


def front_imitation_weight(skill_ids: Tensor, action_step: Tensor) -> Tensor:
    """Fade the Keeper front joint prior as the ordered toe targets take over.

    Count completed controls from zero. The sidestep resumes its stepping
    motion after its pair window. Dive and jump hold the command through
    the last active control. Recovery always uses the full standing pose.
    """
    key = _key_step(skill_ids)
    opening = 1 - action_step / (key - OPEN_LEAD_STEPS)
    release = (action_step - key - SIDESTEP_AFTER_STEPS) / CLOSE_STEPS
    weight = torch.where(skill_ids == SIDESTEP, torch.maximum(opening, release), opening).clamp(0, 1)
    return torch.where(uses_front_pair(skill_ids), weight.square() * (3 - 2 * weight), 1.0)


def _schedule(skill_ids, phase, command_gap_m, open_gap_m, initial_gap_m):
    ids, phase, command, opened, initial = torch.broadcast_tensors(
        skill_ids, phase, command_gap_m, open_gap_m, initial_gap_m,
    )
    key = _key_step(ids)
    open_end = key - OPEN_LEAD_STEPS
    hold_end = key - CLOSE_STEPS
    step = phase.clamp(0, 1) * ACTION_STEPS
    open_progress = (step / open_end).clamp(0, 1)
    close_progress = ((step - hold_end) / (key - hold_end)).clamp(0, 1)
    target = initial + (opened - initial) * open_progress + (command - opened) * close_progress
    return torch.where(uses_front_pair(ids), target, initial), step, open_end, hold_end, key


def gap_target_for_phase(skill_ids, phase, command_gap_m, open_gap_m=GAP_OPEN_M,
                         initial_gap_m=GAP_STANDING_M):
    """With phase in [0, 1], open, hold, then close by the reference interception key."""
    args = (skill_ids, phase, command_gap_m, open_gap_m, initial_gap_m)
    device = next((arg.device for arg in args if torch.is_tensor(arg)), None)
    tensors = [torch.as_tensor(arg, device=device) for arg in args]
    target, _, _, _, _ = _schedule(*tensors)
    return target if any(torch.is_tensor(arg) for arg in args) else float(target.item())


class FrontPairGeometry(NamedTuple):
    actual_m: Tensor
    signed_lateral_m: Tensor
    misalignment_m: Tensor


def front_pair_geometry(toe_xyz_m: Tensor, heading_rad: Tensor | float = 0.0) -> FrontPairGeometry:
    """Use FL minus FR, measured about the robot heading and field vertical."""
    x, y, z = (toe_xyz_m[..., 0, :] - toe_xyz_m[..., 1, :]).unbind(-1)
    heading = torch.as_tensor(heading_rad, dtype=x.dtype, device=x.device)
    cosine, sine = heading.cos(), heading.sin()
    forward = x * cosine + y * sine
    lateral = -x * sine + y * cosine
    return FrontPairGeometry(torch.linalg.vector_norm(torch.stack((x, y, z), dim=-1), dim=-1),
                             lateral, torch.hypot(forward, z))


class FrontPairReward(NamedTuple):
    target_m: Tensor
    actual_m: Tensor
    error_m: Tensor
    signed_lateral_m: Tensor
    misalignment_m: Tensor
    open_reward: Tensor
    hold_reward: Tensor
    close_reward: Tensor

    @property
    def total(self):
        return self.open_reward + self.hold_reward + self.close_reward

    def info(self):
        return {f"pair_gap_{name}": values for name, values in self._asdict().items()}


def front_pair_reward(*, skill_ids: Tensor, phase: Tensor, command_gap_m: Tensor,
                      initial_gap_m: Tensor, toe_xyz_m: Tensor, heading_rad: Tensor,
                      tracking_error_m: Tensor, active: Tensor, valid: Tensor,
                      imitation_mode=KEEPER_V1) -> FrontPairReward:
    """Score ordered lateral closure with a simultaneous midpoint-tracking gate."""
    target, step, open_end, hold_end, key = _schedule(
        skill_ids, phase, command_gap_m, command_gap_m.new_tensor(GAP_OPEN_M), initial_gap_m,
    )
    actual, signed_lateral, misalignment = front_pair_geometry(toe_xyz_m, heading_rad)
    error = (actual - target).abs()
    gap_score = (1 + (error / GAP_TOLERANCE_M).square()).reciprocal()
    sidestep = skill_ids == SIDESTEP
    alignment_scale = torch.where(sidestep, 0.09, ALIGNMENT_TOLERANCE_M)
    alignment = (1 + (misalignment / alignment_scale).square()).reciprocal()
    midpoint = (1 + (tracking_error_m / 0.16).square()).reciprocal()
    valid = valid & active & uses_front_pair(skill_ids) & (step > 0)
    # Sidestep keeps its alternating stance and only gains pair credit around
    # interception. Dive and jump have wider windows and higher credit.
    valid &= ~sidestep | ((step >= open_end) & (step <= key + SIDESTEP_AFTER_STEPS))
    if imitation_mode == KEEPER_V1:
        # The tight product is nearly flat when both gap and alignment miss.
        # Add a wider score on the vector FL - FR relative to (0, target, 0).
        # Crossed feet earn no positive credit, even at the correct distance.
        separation_sq = (signed_lateral - target).square() + misalignment.square()
        capture = (1 + separation_sq / PAIR_CAPTURE_SCALE_M**2).reciprocal()
        ordered = (0.60 * gap_score * alignment + 0.40 * capture) * midpoint
        crossed = 0.20 * torch.tanh(signed_lateral / PAIR_CAPTURE_SCALE_M)
        score = torch.where(signed_lateral > 0, ordered, crossed) * torch.where(sidestep, 0.75, 1.0)
    else:
        valid &= signed_lateral > 0
        score = gap_score * alignment * midpoint * torch.where(sidestep, 0.45, 1.0)
    score = score.masked_fill(~valid, 0)
    open_weight, hold_weight, close_weight = PAIR_REWARD_WEIGHTS
    return FrontPairReward(
        target, actual, error, signed_lateral, misalignment,
        open_weight * score * (step <= open_end),
        hold_weight * score * (step > open_end) * (step <= hold_end),
        close_weight * score * (step > hold_end),
    )
