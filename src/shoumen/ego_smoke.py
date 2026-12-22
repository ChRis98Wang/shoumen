"""Tiny sensor-only CPU forward pass, independent of Kit and physics."""

import torch

from shoumen.assets.t1_joints import STANDING
from shoumen.learning.front_pair import GAP_DEFAULT_M
from shoumen.onboard import _Actor
from shoumen.perception.ego_depth import EGO
from shoumen.perception.ego_fusion import exposure
from shoumen.perception.head_camera import CameraMount
from shoumen.perception.relative_track import RelativeTrack, egocentric_observation
from shoumen.play_skills import load_skill_actors
from shoumen.sim.ego_control import local_observation, stance_anchor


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
    obs = egocentric_observation(
        track,
        0.1,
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
    anchor = stance_anchor(sensors).mean(1, keepdim=True)
    low = local_observation(
        sensors[:, None].expand(-1, 16, -1),
        torch.zeros(1),
        q[:, None].expand(-1, 15, -1),
        anchor.expand(-1, 5, -1),
        torch.tensor([-1]),
        gap,
    )
    _, actors, _ = load_skill_actors(args.low_level_dir)
    controls = torch.cat([actor(low) for actor in actors])
    if controls.shape != (3, 12) or not controls.isfinite().all():
        raise ValueError("Invalid frozen skill output")
    return dict(
        cpu_smoke=True,
        physics=False,
        gru=list(track.slots(0.1).shape),
        obs=list(obs.shape),
        action=list(action.shape),
        stand=True,
        low=list(low.shape),
        controls=list(controls.shape),
    )
