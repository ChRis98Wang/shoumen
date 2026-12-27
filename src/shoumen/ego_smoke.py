"""Tiny sensor-only CPU forward pass, independent of Kit and physics."""

from math import ceil

import torch

from shoumen.assets.t1_joints import STANDING
from shoumen.learning.front_pair import GAP_DEFAULT_M
from shoumen.onboard import _Actor
from shoumen.perception.ego_depth import EGO
from shoumen.perception.ego_fusion import exposure
from shoumen.perception.head_camera import CameraMount
from shoumen.perception.relative_track import RelativeTrack, egocentric_observation
from shoumen.play_skills import load_skill_actors
from shoumen.low_level_replay import keeper_command, keeper_observation
from shoumen.perception.relative_memory import front_toes
from shoumen.ego_clock import PLANNER_HZ, PLANNER_PREPARATION_STEPS


@torch.inference_mode()
def smoke(args, policy):
    track = RelativeTrack(1, "cpu", args.predictor)
    mount = CameraMount.from_json(args.calibration)
    q = torch.tensor(STANDING)[None]
    tilt = torch.zeros(1, 2)
    gap = torch.full((1,), GAP_DEFAULT_M)
    frame = torch.zeros(1, EGO.height, EGO.width)
    point, valid, descriptor = track.detector(frame)
    body = exposure(point, q, tilt, mount, q[0], torch.zeros_like(q), torch.zeros(1, 3))
    track.capture(torch.cat((body, descriptor), -1), valid, 0.0, torch.tensor([0.1]))
    decision_s = ceil(0.1 * PLANNER_HZ) / PLANNER_HZ
    obs = egocentric_observation(
        track,
        decision_s,
        encoders_imu=torch.cat((q, tilt), 1)[:, None].expand(-1, 6, -1),
        targets=q[:, None].expand(-1, 6, -1),
        skill=torch.zeros(1, dtype=torch.long),
        coefficients=torch.zeros(1, 12),
        phase=torch.zeros(1),
        command_gap=gap,
    )
    action, _, value = policy.act(obs, deterministic=True)
    replay = _Actor(policy.state_dict(), policy.allowed_skills)(obs)
    torch.testing.assert_close(action, replay)
    if action.shape != (1, 14) or action.any() or not value.isfinite().all():
        raise ValueError("Expected STAND without two delivered exposures")
    sensors = torch.cat((q, tilt, torch.zeros(1, 1)), 1)
    # Use the same command preview and FK path as the frozen 50 Hz controller.
    from shoumen.learning.front_pair import decode_midpoint_curves

    skills = torch.arange(1, 4)
    _, points = decode_midpoint_curves(skills, q.new_zeros((3, 4, 3)), front_toes(q).expand(3, -1, -1))
    curve, phase, opening = keeper_command(skills, torch.full_like(skills, -PLANNER_PREPARATION_STEPS),
                                           points, gap.expand(3))
    low = keeper_observation(curve, phase, opening, sensors[:, None].expand(3, 16, -1),
                             q[:, None].expand(3, 15, -1), torch.zeros(3))
    _, actors, _ = load_skill_actors(args.low_level_dir)
    controls = torch.cat([actor(row) for actor, row in zip(actors, low.split(1), strict=True)])
    if controls.shape != (3, 12) or not controls.isfinite().all():
        raise ValueError("Invalid frozen skill output")
    return dict(
        cpu_smoke=True,
        physics=False,
        gru=list(track.slots(decision_s).shape),
        obs=list(obs.shape),
        action=list(action.shape),
        stand=True,
        low=list(low.shape),
        controls=list(controls.shape),
    )
