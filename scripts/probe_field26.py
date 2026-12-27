"""One-second, ball-free CPU replay of the frozen field26 #2052 planner at stand.

Run as a standalone process using the archived field26 runtime. Both arms share
the rendered depth, sensor noise, packet drops and delays. No physics or updates.
"""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = Path("runs/calibration/head_camera.json")
MAX_DISTANCE_M = .10


def confirmed_visibility(point, seen, other_point, other_seen):
    """The auxiliary CNN can only veto a primary detection, never replace its features."""
    return seen & other_seen & ((point - other_point).norm(dim=-1) <= MAX_DISTANCE_M)


class Outcomes:
    """Each no-ball scene contributes at most one false command."""
    def __init__(self, n):
        self.first = torch.zeros(n, dtype=torch.long)
        self.head = torch.zeros(n, dtype=torch.bool)
        self.delivered = torch.zeros_like(self.head)
        self.forecast = torch.zeros_like(self.head)

    def record(self, command):
        self.first = torch.where(self.first == 0, command, self.first)

    def summary(self, mask):
        return dict(n=int(mask.sum()), head_near_exposure=int(self.head[mask].sum()),
                    false_delivered=int(self.delivered[mask].sum()), forecast=int(self.forecast[mask].sum()),
                    command=int((self.first[mask] > 0).sum()),
                    by_skill=torch.bincount(self.first[mask], minlength=4).tolist())


def checkpoint(directory, calibration):
    state = json.loads((directory / "checkpoint.json").read_text())
    raw = (directory / "latest.pt").read_bytes()
    if state["run"] != "field26" or state["iteration"] != 2052 or sha256(raw).hexdigest() != state["sha256"]:
        raise ValueError("Expected the verified field26 #2052 checkpoint")
    ck = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    identity, dr = ck["identity"], ck["dec26_dr"]
    if (ck["updates"] != 2052 or identity["forecast_steps"] != [13, 14, 15]
            or identity["planner_hz"] != 10 or identity["control_hz"] != 30
            or dr["name"] != "field" or dr["exposure_hz"] != 50
            or dr["publish_hz"] != 10 or dr["policy_hz"] != 10):
        raise ValueError("Unexpected field26 forecast or sensor clock")
    if sha256(calibration.read_bytes()).hexdigest() != identity["calibration_sha256"]:
        raise ValueError("Camera calibration does not match field26")
    return ck, state


@torch.inference_mode()
def run(args):
    # The archived package must take precedence over this checkout's training code.
    os.environ["DR26"] = "field"
    sys.path[:0] = [str(args.compat / "shoumen/src"), str(args.compat / "planner"),
                    str(ROOT / "src/shoumen/perception")]
    import newton
    import warp as wp
    from people import PitchPeople
    from dr_camera import AlignedCamera
    import dr_sensor as ds
    import inbound
    from shoumen.learning.planner import make_policy
    from shoumen.learning.front_pair import GAP_DEFAULT_M
    from shoumen.assets.t1_joints import STANDING
    from shoumen.perception.depth_cnn import load_detector
    from shoumen.perception.ego_fusion import exposure
    from shoumen.perception.head_camera import CameraMount, rotation_from_xyzw
    from shoumen.perception.relative_track import RelativeTrack, egocentric_observation

    n = args.scenes
    ck, state = checkpoint(args.run_dir, args.calibration)
    identity = ck["identity"]
    mount = CameraMount.from_json(args.calibration)
    report = dict(seed=args.seed, scenes=n, checkpoint=state, predictor_sha256=identity["predictor_sha256"],
                  calibration_sha256=identity["calibration_sha256"], duration_ms=1000,
                  exposure_hz=50, publish_hz=10, planner_hz=10)
    aux = None
    if args.confirm_detector:
        raw = args.confirm_detector.read_bytes()
        payload = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
        aux = load_detector(payload.get("detector", payload), "cpu", identity["calibration_sha256"])
        report["confirmation"] = dict(sha256=sha256(raw).hexdigest(), threshold=aux.threshold,
                                      max_distance_m=MAX_DISTANCE_M)
    tracks, frames, outcomes = {}, {}, {}
    for name in (("original", "confirmed") if aux is not None else ("original",)):
        track = RelativeTrack(n, "cpu", args.run_dir / "predictor.pt")
        if track.sha256 != identity["predictor_sha256"] or track.calibration_sha256 != identity["calibration_sha256"]:
            raise ValueError("Predictor does not match the field26 policy and camera")
        tracks[name], frames[name], outcomes[name] = track, ds.Frames(n, "cpu"), Outcomes(n)
    policy = make_policy(identity["skills"], ego_depth=True).eval()
    policy.load_state_dict(ck["policy"], strict=True)
    rng = torch.Generator().manual_seed(args.seed)
    ids = torch.arange(n)
    scene = PitchPeople(torch.zeros(n, 3), args.seed)
    scene.reset(ids)
    builder = newton.ModelBuilder()
    for _ in range(n):
        builder.begin_world()
        floor = wp.transform(wp.vec3(0., 0., -.05), wp.quat_identity())
        builder.add_shape_box(body=-1, xform=floor, hx=8., hy=8., hz=.05)
        builder.end_world()
    model = builder.finalize(device="cpu")
    cam = AlignedCamera(model, args.calibration, randomize=True, generator=rng)
    cam.detector = tracks["original"].detector
    cam.fixed_mount(rng)
    dj, di, cam.delay_ms = ds.sample_delays(n, "cpu", rng)
    cam.reset(0., ids)
    q = torch.tensor(STANDING).repeat(n, 1)
    pose = torch.tensor([[.2, 0., .395, 0., 0., 0., 1.]]).repeat(n, 1)
    position = pose[:, :3] + cam.translation
    hist = ds.History(n, "cpu")
    hist.reset(ids, ds.pack(q, q*0, q[:, :2]*0, q[:, :3]*0))
    fb = torch.cat((q, q[:, :2]*0), 1)[:, None].repeat(1, 6, 1)
    # Cache only the static floor. Bypass measurement to avoid advancing the RNG.
    with patch.object(cam, "_measure", lambda raw, rows: (raw,)):
        background = cam.optical_detection(model.state(), pose)[0]
    depth = []
    if aux is not None:
        cam.record_depth = lambda frame, received: depth.append(frame)
    for ms in range(0, 1001, 20):
        z = background.clone()
        scene.frame.fill_(ms / 100.)  # PitchPeople's archived clock is 10 Hz.
        heads = scene.centers()[..., :3]
        heads[..., 0] -= .055
        scene.render(z, position, cam.q)
        point, seen, features, received = cam._measure(z, ids)
        visible = {"original": seen}
        if aux is not None:
            other, other_seen, _ = aux(depth.pop())
            visible["confirmed"] = confirmed_visibility(point, seen, other, other_seen)
        enc, dq, tilt, gyro = hist.read(ms, dj, di, cam.level.proprio, rng)
        # Always use the primary point and descriptor, even for the confirmed arm.
        sample = torch.cat((exposure(point, enc, tilt, mount, q, dq, gyro), features), 1)
        for name, buffer in frames.items():
            buffer.store(ms, sample, visible[name], received, ids if ms == 0 else None)
        if ms and ms % 100 == 0:
            fb = torch.cat((fb[:, 1:], torch.cat((enc, tilt), 1)[:, None]), 1)
            for name, track in tracks.items():
                _, _, delivered = ds.publish(track, frames[name], ms, cam.delay_ms)
                obs = egocentric_observation(
                    track, ms*.001, encoders_imu=fb, targets=q[:, None].expand(n, 6, 12),
                    skill=torch.zeros(n, dtype=torch.long), coefficients=torch.zeros(n, 12),
                    phase=torch.zeros(n), command_gap=torch.full((n,), GAP_DEFAULT_M))
                outcomes[name].delivered |= delivered
                outcomes[name].forecast |= obs[:, 158] > .5
                raw = policy.act(obs, deterministic=True)[0]
                outcomes[name].record(inbound.select(obs, raw, "roll")[:, 0].long())
        # Ground truth contributes only to reporting, never to either planner.
        world = (rotation_from_xyzw(cam.q) @ point[..., None]).squeeze(-1) + position
        near = ((heads - world[:, None]).norm(dim=-1) < .15) & (scene.layout[..., 0] > 0)
        for name, result in outcomes.items():
            result.head |= received & visible[name] & near.any(1)

    for name, result in outcomes.items():
        report[name] = dict(clear=result.summary(~scene.active), people=result.summary(scene.active))
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=8402)
    p.add_argument("--scenes", type=int, default=256)
    p.add_argument("--compat", type=Path, required=True, help="Archived field26 runtime with shoumen/src and planner")
    p.add_argument("--run-dir", type=Path, required=True, help="Archive with checkpoint.json, latest.pt, predictor.pt")
    p.add_argument("--calibration", type=Path, default=next(
        (base / CALIBRATION for base in (ROOT, ROOT.parent.parent) if (base / CALIBRATION).is_file()),
        ROOT / CALIBRATION))
    p.add_argument("--confirm-detector", type=Path, help="Also evaluate same-frame CNN agreement")
    p.add_argument("--output", type=Path, help="Write a new JSON file")
    args = p.parse_args()
    if args.scenes < 1:
        p.error("Expected at least one scene")
    if args.output and args.output.exists():
        p.error("Output already exists")
    import warp as wp
    torch.set_num_threads(4)
    with wp.ScopedDevice("cpu"):
        report = json.dumps(run(args), indent=2)
    print(report)
    if args.output:
        with args.output.open("x") as f:
            print(report, file=f)


if __name__ == "__main__":
    main()
