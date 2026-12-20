"""T1 Keeper observation and offline 50 Hz replay. No simulator or motor transport."""

import math
from typing import NamedTuple

import torch

from shoumen.assets.t1_joints import STANDING
from shoumen.learning.front_pair import (
    GAP_DEFAULT_M, append_gap_observation, decode_gap, decode_midpoint_curves,
)
from shoumen.learning.imitation import VIDEO_ACTION_SCALE_RAD
from shoumen.learning.motion import LEG_POSITION_LIMITS, STAND
from shoumen.learning.observations import skill_observation
from shoumen.perception.relative_memory import front_toes
from shoumen.timing import ACTIVE_STEPS, CONTROL_HZ, PREPARATION_STEPS


FILTER_HZ = 4.0
RETURN_HOLD_STEPS = CONTROL_HZ // 2
RETURN_RAMP_STEPS = CONTROL_HZ
RETURN_FLOOR = 0.10


def residual_scale(age):
    """Scale the stance residual before clipping, counting already completed steps."""
    t = ((age - ACTIVE_STEPS + 1 - RETURN_HOLD_STEPS) / RETURN_RAMP_STEPS).clamp(0, 1)
    # Keep the same phase, end time and floor. Delay part of the taper to
    # leave more room for steering during the first second after landing.
    t = t * (0.6 + 0.4 * t)
    return 1.0 - (1.0 - RETURN_FLOOR) * t.square() * (3.0 - 2.0 * t)


def keeper_command(skill, age, points, gap):
    """Show commands from commitment onwards, then encode elapsed recovery time."""
    committed = (skill != STAND) & (age >= -PREPARATION_STEPS)
    visible = committed & (age < ACTIVE_STEPS)
    curve = torch.where(visible[:, None, None], points, points[:, :1])
    duration = RETURN_HOLD_STEPS + RETURN_RAMP_STEPS
    recovery = (age - ACTIVE_STEPS).clamp(0, duration)
    phase = age.clamp_max(ACTIVE_STEPS) / ACTIVE_STEPS + recovery / duration
    return curve, phase.masked_fill(~committed, 0.), gap.masked_fill(~committed, GAP_DEFAULT_M)


def keeper_observation(points, phase, command_gap, sensors, targets, reset_yaw):
    """Build 438 features from command offsets and received proprioceptive samples."""
    q = sensors[..., :12]
    delta = sensors[..., 14] - reset_yaw[:, None]
    yaw = torch.atan2(delta.sin(), delta.cos())
    attitude = torch.cat((sensors[..., 12:14], yaw[..., None]), -1)
    obs = skill_observation(points - points[:, :1], phase, q, attitude, targets)
    # A delayed or noisy encoder sample must affect the gap and the q history together.
    toes = front_toes(q[:, -1])
    gap = (toes[:, 0] - toes[:, 1]).norm(dim=-1)
    return append_gap_observation(obs, command_gap, gap)


class ReplayStep(NamedTuple):
    target: torch.Tensor
    filtered: torch.Tensor
    observation: torch.Tensor
    skill: int
    age: int | None


def _vector(value, width, name):
    vector = torch.as_tensor(value, dtype=torch.float32, device="cpu")
    if vector.shape != (width,) or not vector.isfinite().all():
        raise ValueError(f"Expected {width} finite values for {name}")
    return vector


class KeeperReplay:
    """Replay one shot on CPU with three normalized Actors in sidestep, dive, jump order.

    Reset in stance at t0, then call control at t0+20 ms and each subsequent sample.
    Each q/RPY row is the latest one delivered at that time, in radians. The returned
    clipped target feeds the next history row. The filtered target is the simulated
    position setpoint, not a torque command. No contact or feedback is synthesized.
    """

    def __init__(self, actors):
        self._actors = tuple(actors)
        if len(self._actors) != 3 or not all(callable(actor) for actor in self._actors):
            raise ValueError("Provide three CPU Actors in sidestep, dive, jump order")
        self._stance = torch.tensor(STANDING, dtype=torch.float32)
        self._scale = torch.tensor(VIDEO_ACTION_SCALE_RAD, dtype=torch.float32)
        self._lower, self._upper = torch.tensor(LEG_POSITION_LIMITS, dtype=torch.float32).T
        self._alpha = -math.expm1(-math.tau * FILTER_HZ / CONTROL_HZ)
        self._stamp = None

    @torch.inference_mode()
    def reset(self, stamp_s, *, q, rpy):
        self._stamp = None
        if not math.isfinite(stamp_s):
            raise ValueError("Expected a finite reset timestamp in seconds")
        row = torch.cat((_vector(q, 12, "q"), _vector(rpy, 3, "rpy")))
        self._yaw0 = row[-1:]
        self._sensors = row.repeat(1, 16, 1)
        self._targets = self._stance.repeat(1, 15, 1)
        self._target = self._filtered = self._stance
        self._skill = STAND
        self._age = None
        self._points = row.new_zeros(1, 5, 3)
        self._gap = row.new_full((1,), GAP_DEFAULT_M)
        self._stamp = float(stamp_s)

    def _submit(self, request):
        request = _vector(request, 14, "Planner request")
        skill = int(request[0])
        if skill not in range(4) or request[0] != skill or (request[1:].abs() > 1.).any():
            raise ValueError("Expected a skill ID 0–3 and 13 normalized commands")
        if self._skill != STAND or skill == STAND:
            return
        self._skill = skill
        self._age = -PREPARATION_STEPS
        # Zero anchor gives the same offsets as subtracting P0 on a translated curve.
        _, self._points = decode_midpoint_curves(
            torch.tensor([skill]), request[1:13].reshape(1, 4, 3), request.new_zeros(1, 2, 3),
        )
        self._gap = decode_gap(request[13:])

    @torch.inference_mode()
    def control(self, stamp_s, *, q, rpy, request=None):
        """Consume one completed window and predict the next, locking the first request."""
        if self._stamp is None:
            raise ValueError("Reset in stance before replay")
        previous, self._stamp = self._stamp, None  # Any invalid window requires a fresh reset.
        if not .5 <= (stamp_s - previous) * CONTROL_HZ < 1.5:
            raise ValueError("Expected consecutive 50 Hz samples")
        sample = torch.cat((_vector(q, 12, "q"), _vector(rpy, 3, "rpy")))
        self._sensors = torch.cat((self._sensors[:, 1:], sample[None, None]), dim=1)
        self._targets = torch.cat((self._targets[:, 1:], self._target[None, None]), dim=1)
        if request is not None:
            self._submit(request)
        age = torch.tensor([self._age if self._age is not None else 0])
        command = keeper_command(torch.tensor([self._skill]), age, self._points, self._gap)
        obs = keeper_observation(*command, self._sensors, self._targets, self._yaw0)
        if not obs.isfinite().all():
            raise ValueError("Nonfinite low-level observation")
        if self._skill != STAND:
            action = self._actors[self._skill - 1](obs)
            if (not isinstance(action, torch.Tensor) or action.shape != (1, 12)
                    or action.device.type != "cpu" or action.dtype != torch.float32
                    or not action.isfinite().all() or (action.abs() > 1.).any()):
                raise ValueError("Expected normalized CPU float32 Actor output of shape [1,12]")
            residual = action[0] * residual_scale(age)
            self._target = (self._stance + self._scale * residual).clamp(self._lower, self._upper)
        self._filtered = torch.lerp(self._filtered, self._target, self._alpha)
        result = ReplayStep(self._target.clone(), self._filtered.clone(), obs[0], self._skill, self._age)
        if self._age is not None:
            self._age += 1
        self._stamp = float(stamp_s)
        return result
