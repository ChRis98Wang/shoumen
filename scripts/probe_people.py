"""CPU check of false detections, forecasts and optional Planner commits with no ball."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import newton
import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shoumen.assets.t1_joints import STANDING
from shoumen.ego_clock import EGO_TIMING
from shoumen.learning.front_pair import GAP_DEFAULT_M
from shoumen.onboard import _load_actor
from shoumen.perception.depth_cnn import load_detector
from shoumen.perception.ego_depth import EGO
from shoumen.perception.ego_fusion import FORECAST_STEPS, exposure
from shoumen.perception.ego_tof import FmnCamera, RAMP_CONTROLS
from shoumen.perception.head_camera import CameraMount, rotation_from_xyzw
from shoumen.perception.relative_memory import history, physical_forecast, relative_measurement
from shoumen.perception.relative_track import RelativeTrack, egocentric_observation


@torch.no_grad()
def probe(model, detector, calibration, seed, frames, *, planner=None):
    """Fixed standing robot, randomized mounts, final ToF profile, no moving ball."""
    n = model.world_count
    ids = torch.arange(n)
    state = model.state()
    mount = CameraMount.from_json(calibration)
    cam = FmnCamera(model, calibration, randomize=True, generator=torch.Generator().manual_seed(seed))
    cam.detector = detector
    cam.enable_people(torch.zeros(n, 3), seed)
    cam.steps.fill_(RAMP_CONTROLS)
    cam.reset(0., ids)
    sent = []
    cam.record_depth = lambda _, ok: sent.append(ok)
    pose = torch.tensor([[.2, 0., .395, 0., 0., 0., 1.]]).repeat(n, 1)
    q = torch.tensor(STANDING).repeat(n, 1)
    tilt = torch.zeros(n, 2)
    readings, hits, head_hits, samples = [], [], [], []
    if planner is not None:
        track, actor = planner
        if detector is not track.detector or track.calibration_sha256 != sha256(calibration.read_bytes()).hexdigest():
            raise ValueError("Expected the exact frozen detector and calibration for this Planner")
        # Each scene ends at its first non-STAND output. Uncommitted lanes stay in stance.
        first = torch.zeros(n, dtype=torch.long)
        standing = dict(encoders_imu=torch.cat((q, tilt), 1)[:, None].expand(n, 6, 14),
                        targets=q[:, None].expand(n, 6, 12), skill=torch.zeros_like(first),
                        coefficients=torch.zeros(n, 12), phase=torch.zeros(n),
                        command_gap=torch.full((n,), GAP_DEFAULT_M))
    for _ in range(frames):
        heads = cam.people.centers()[..., :3]
        heads[..., 0] -= .055
        point, ok, descriptor = cam.optical_detection(state, pose)
        if planner is not None:
            body = exposure(point, q, tilt, mount, q, torch.zeros_like(q), torch.zeros(n, 3))
            samples.append(torch.cat((body, descriptor), -1))
        xyz = (rotation_from_xyzw(cam.q) @ point[..., None]).squeeze(-1) + pose[:, :3] + cam.translation
        near = ((heads - xyz[:, None]).norm(dim=-1) < .15) & (cam.people.layout[..., 0] > 0)
        head_hits.append(ok & near.any(1))
        hits.append(ok)
        readings.append(relative_measurement(point, q, tilt, mount))
    hits, readings = torch.stack(hits), torch.stack(readings)
    received = torch.cat(sent).view(frames, n)
    # Use the same causal four-slot visibility and speed test as the GRU.
    delay = (EGO.hz * (cam.buffer.sampled_delay_s - 1e-8)).ceil().long()
    forecasts = []
    # Drain delayed final frames. Never treat padding as a new measurement.
    for step in range(frames + int(delay.max())):
        slots = step - delay[:, None] + torch.arange(-3, 1)
        index = slots.clamp(0, frames - 1)
        visible = hits[index, ids[:, None]] & (slots >= 0) & (slots < frames)
        x = history(readings[index, ids[:, None]], (step - slots)/EGO.hz, visible)
        live = step < frames + delay
        forecasts.append(physical_forecast(x, FORECAST_STEPS)[1] & live)
        if planner is not None:
            now = step / EGO.hz
            if step < frames:
                track.capture(samples[step], hits[step], now, cam.buffer.sampled_delay_s)
            obs = egocentric_observation(track, now, **standing)
            if not torch.equal((obs[:, 158] > .5) & live, forecasts[-1]):
                raise RuntimeError("Forecast validity differs between the probe and the deployed GRU")
            command = actor(obs)[:, 0].long()
            first = torch.where(live & (first == 0), command, first)
    result = {}
    for name, mask in (("clear", ~cam.people.active), ("people", cam.people.active)):
        result[name] = dict(scenes=int(mask.sum()), received=int(received[:, mask].sum()),
                            false_detections=int(hits[:, mask].sum()),
                            within_15cm_of_head=int(torch.stack(head_hits)[:, mask].sum()),
                            scenes_with_false_forecast=int(torch.stack(forecasts)[:, mask].any(0).sum()),
                            scenes_by_last_exposure=int(torch.stack(forecasts[:frames])[:, mask].any(0).sum()))
        if planner is not None:
            counts = torch.bincount(first[mask], minlength=4).tolist()
            result[name].update(scenes_with_false_commit=sum(counts[1:]),
                                first_skill=dict(zip(("stand", "sidestep", "dive", "jump"), counts)))
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True, help="detector.pt or predictor.pt")
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, help="Also run the matched frozen Planner with --weights predictor.pt")
    p.add_argument("--seed", type=int, default=8401)
    p.add_argument("--scenes", type=int, default=256)
    p.add_argument("--frames", type=int, default=EGO.hz, help="Number of exposures, default one second")
    args = p.parse_args()
    if args.scenes < 1 or args.frames < 4:
        p.error("Use a positive scene count and >=4 frames")
    torch.set_num_threads(1)
    payload = torch.load(args.weights, weights_only=True, map_location="cpu")
    detector_payload = payload.get("detector", payload)
    planner, meta = None, {}
    if args.checkpoint:
        track = RelativeTrack(args.scenes, "cpu", args.weights)
        saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        planner = track, _load_actor(saved, track, "cpu")
        detector = track.detector
        meta = dict(planner_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(), update=saved.get("updates"))
    else:
        detector = load_detector(detector_payload, "cpu", sha256(args.calibration.read_bytes()).hexdigest())
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        for _ in range(args.scenes):
            builder.begin_world()
            floor = wp.transform(wp.vec3(0., 0., -.05), wp.quat_identity())
            builder.add_shape_box(body=-1, xform=floor, hx=8., hy=8., hz=.05)
            builder.end_world()
        result = probe(builder.finalize(device="cpu"), detector, args.calibration, args.seed, args.frames, planner=planner)
    print(json.dumps(dict(seed=args.seed, frames=args.frames, hz=EGO.hz, threshold=detector.threshold,
                          ego_timing=EGO_TIMING, detector_timing=detector_payload.get("ego_timing", "standard"),
                          weights_sha256=sha256(args.weights.read_bytes()).hexdigest(), **meta, **result), indent=2))


if __name__ == "__main__":
    main()
