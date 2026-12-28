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
from shoumen.ego_clock import DECISIONS_PER_CAPTURE, EGO_TIMING, PLANNER_HZ
from shoumen.learning.front_pair import GAP_DEFAULT_M
from shoumen.onboard import _load_actor
from shoumen.perception.depth_cnn import load_detector
from shoumen.perception.ego_depth import EGO
from shoumen.perception.ego_fusion import FORECAST_STEPS, exposure
from shoumen.perception.ego_tof import FmnCamera, RAMP_CONTROLS
from shoumen.perception.head_camera import CameraMount, rotation_from_xyzw
from shoumen.perception.relative_memory import history, physical_forecast, relative_measurement
from shoumen.perception.relative_track import RelativeTrack, egocentric_observation


SKILLS = ("stand", "sidestep", "dive", "jump")


def _decisions(readings, hits, delay_s, *, samples=None, planner=None, standing=None):
    """Re-evaluate after each decision interval, through the last delivery per lane."""
    frames, n = hits.shape
    ids = torch.arange(n)
    stride = DECISIONS_PER_CAPTURE
    last_capture = (frames - 1) * stride
    delay = ((delay_s - 1e-8) * PLANNER_HZ).ceil().long()
    forecasts = []
    first = first_tick = None
    if planner is not None:
        track, actor = planner
        track.reset(ids)
        first = torch.zeros(n, dtype=torch.long)
        first_tick = torch.full_like(first, -1)
    for step in range(last_capture + int(delay.max()) + 1):
        # Independent check of the causal windows. Increasing the decision
        # rate must not fabricate a second measurement or advance the camera.
        slots = (step - delay[:, None]) // stride + torch.arange(-3, 1)
        index = slots.clamp(0, frames - 1)
        visible = hits[index, ids[:, None]] & (slots >= 0) & (slots < frames)
        ages = (step - slots * stride) / PLANNER_HZ
        x = history(readings[index, ids[:, None]], ages, visible)
        live = step <= last_capture + delay
        forecasts.append(physical_forecast(x, FORECAST_STEPS)[1] & live)
        if planner is not None:
            now = step / PLANNER_HZ
            if step <= last_capture and step % stride == 0:
                i = step // stride
                track.capture(samples[i], hits[i], now, delay_s)
            obs = egocentric_observation(track, now, **standing)
            if not torch.equal((obs[:, 158] > .5) & live, forecasts[-1]):
                raise RuntimeError("Forecast validity differs between the probe and the deployed GRU")
            command = actor(obs)[:, 0].long()
            trigger = live & (first == 0) & (command != 0)
            first[trigger] = command[trigger]
            first_tick[trigger] = step
    return dict(forecasts=torch.stack(forecasts), first=first, first_tick=first_tick)


def _trace(cam, state, pose, q, tilt, mount, frames, planner):
    n = len(q)
    sent, readings, hits, head_hits, samples = [], [], [], [], []
    cam.record_depth = lambda _, ok: sent.append(ok)
    exposed = torch.zeros(n, dtype=torch.bool)
    standing = None
    if planner is not None:
        standing = dict(encoders_imu=torch.cat((q, tilt), 1)[:, None].expand(n, 6, 14),
                        targets=q[:, None].expand(n, 6, 12), skill=torch.zeros(n, dtype=torch.long),
                        coefficients=torch.zeros(n, 12), phase=torch.zeros(n),
                        command_gap=torch.full((n,), GAP_DEFAULT_M))
    for _ in range(frames):
        if cam.people is not None:
            heads = cam.people.head_centers()[..., :3]
        point, ok, descriptor = cam.optical_detection(state, pose)
        if planner is not None:
            body = exposure(point, q, tilt, mount, q, torch.zeros_like(q), torch.zeros(n, 3))
            samples.append(torch.cat((body, descriptor), -1))
        head = torch.zeros_like(ok)
        if cam.people is not None:
            if cam.people.record_occlusion:
                exposed |= cam.people.occluded.flatten(1).any(1)
            xyz = (rotation_from_xyzw(cam.q) @ point[..., None]).squeeze(-1) + pose[:, :3] + cam.translation
            near = ((heads - xyz[:, None]).norm(dim=-1) < .15) & (cam.people.layout[..., 0] > 0)
            head = ok & near.any(1)
        head_hits.append(head)
        hits.append(ok)
        readings.append(relative_measurement(point, q, tilt, mount))
    hits = torch.stack(hits)
    decisions = _decisions(torch.stack(readings), hits, cam.buffer.sampled_delay_s,
                           samples=samples, planner=planner, standing=standing)
    return dict(hits=hits, head_hits=torch.stack(head_hits), received=torch.cat(sent).view(frames, n),
                exposed=exposed, **decisions)


def _summary(trace, mask):
    hits, forecasts = trace["hits"], trace["forecasts"]
    last_capture = (len(hits) - 1) * DECISIONS_PER_CAPTURE
    result = dict(scenes=int(mask.sum()), received=int(trace["received"][:, mask].sum()),
                  false_detections=int(hits[:, mask].sum()),
                  within_15cm_of_head=int(trace["head_hits"][:, mask].sum()),
                  scenes_with_false_forecast=int(forecasts[:, mask].any(0).sum()),
                  scenes_by_last_exposure=int(forecasts[:last_capture + 1, mask].any(0).sum()))
    if trace["first"] is not None:
        counts = torch.bincount(trace["first"][mask], minlength=4).tolist()
        result.update(scenes_with_false_commit=sum(counts[1:]), first_skill=dict(zip(SKILLS, counts)))
    return result


def _joint(clear, people):
    """Count matched binary outcomes. A positive delta means more false positives with people."""
    delta = int(people.sum() - clear.sum())
    return dict(total=clear.numel(), neither=int((~clear & ~people).sum()), both=int((clear & people).sum()),
                only_clear=int((clear & ~people).sum()), only_people=int((people & ~clear).sum()),
                delta_count=delta, delta_pp=100 * delta / clear.numel() if clear.numel() else None)


def _paired(clear, people, active):
    # Include only lanes where the people renderer changed a depth pixel.
    mask = people["exposed"]
    received = people["received"] & mask[None]
    if not torch.equal(clear["received"], people["received"]):
        raise RuntimeError("Unmatched ToF dropouts")
    if not torch.equal(clear["hits"][:, ~mask], people["hits"][:, ~mask]):
        raise RuntimeError("Unchanged lanes must reproduce identical detections")
    result = dict(assigned_scenes=int(active.sum()), exposed_scenes=int(mask.sum()),
                  clear=_summary(clear, mask), people=_summary(people, mask),
                  false_detections=_joint(clear["hits"][received], people["hits"][received]),
                  false_forecast_scenes=_joint(clear["forecasts"].any(0)[mask], people["forecasts"].any(0)[mask]))
    if people["first"] is not None:
        a, b = clear["first"] != 0, people["first"] != 0
        result["false_commit_scenes"] = _joint(a[mask], b[mask])
        events = []
        for lane in (mask & (a | b)).nonzero(as_tuple=True)[0].tolist():
            row = dict(lane=lane)
            for group, trace in (("clear", clear), ("people", people)):
                tick = int(trace["first_tick"][lane])
                row[group] = dict(skill=SKILLS[int(trace["first"][lane])],
                                  submit_ms=round(1000 * tick / PLANNER_HZ) if tick >= 0 else None)
            row["delta_ms"] = (row["people"]["submit_ms"] - row["clear"]["submit_ms"]
                               if a[lane] and b[lane] else None)
            events.append(row)
        result["first_false_commits"] = events
    return result


@torch.no_grad()
def probe(model, detector, calibration, seed, frames, *, planner=None, paired=False, walking_people=False):
    """Fixed standing robot, randomized mounts, final ToF profile, no moving ball."""
    n = model.world_count
    state = model.state()
    mount = CameraMount.from_json(calibration)
    if planner is not None:
        track, _ = planner
        if detector is not track.detector or track.calibration_sha256 != sha256(calibration.read_bytes()).hexdigest():
            raise ValueError("Expected the exact frozen detector and calibration for this Planner")
    cam = FmnCamera(model, calibration, randomize=True, generator=torch.Generator().manual_seed(seed))
    cam.detector = detector
    cam.enable_people(torch.zeros(n, 3), seed)
    cam.people.walking = walking_people
    cam.people.record_occlusion = paired
    cam.steps.fill_(RAMP_CONTROLS)
    cam.reset(0., torch.arange(n))
    active = cam.people.active
    pose = torch.tensor([[.2, 0., .395, 0., 0., 0., 1.]]).repeat(n, 1)
    args = (cam, state, pose, torch.tensor(STANDING).repeat(n, 1), torch.zeros(n, 2), mount, frames, planner)
    rng = cam.profile_rng.get_state()
    people = _trace(*args)
    result = dict(clear=_summary(people, ~active), people=_summary(people, active))
    if paired:
        # Reuse the same scene, camera calibration, DR draws and per-lane
        # delivery times. Only the pre-noise people overlay is removed.
        cam.people = None
        cam.profile_rng.set_state(rng)
        clear = _trace(*args)
        result["paired"] = _paired(clear, people, active)
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True, help="detector.pt or predictor.pt")
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, help="Also run the matched frozen Planner with --weights predictor.pt")
    p.add_argument("--paired", action="store_true", help="Replay the same lanes and ToF draws without people")
    p.add_argument("--walking-people", action="store_true", help="Place moving walkers on every pitch")
    p.add_argument("--output", type=Path, help="Save a clean JSON report in a new file")
    p.add_argument("--seed", type=int, default=8401)
    p.add_argument("--scenes", type=int, default=256)
    p.add_argument("--frames", type=int, default=EGO.hz, help="Number of exposures, default one second")
    args = p.parse_args()
    if args.scenes < 1 or args.frames < 4:
        p.error("Use a positive scene count and >=4 frames")
    if args.output is not None and args.output.exists():
        p.error("Use a new report path")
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
        result = probe(builder.finalize(device="cpu"), detector, args.calibration, args.seed, args.frames,
                       planner=planner, paired=args.paired, walking_people=args.walking_people)
    report = dict(seed=args.seed, frames=args.frames, hz=EGO.hz, planner_hz=PLANNER_HZ, threshold=detector.threshold,
                  ego_timing=EGO_TIMING, walking_people=args.walking_people,
                  detector_timing=detector_payload.get("ego_timing", "standard"),
                  calibration_sha256=sha256(args.calibration.read_bytes()).hexdigest(),
                  weights_sha256=sha256(args.weights.read_bytes()).hexdigest(), **meta, **result)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            print(payload, file=stream)
    print(payload)


if __name__ == "__main__":
    main()
