"""Replay archived ToF frames on CPU with and without visual walkers, using two frozen CNNs."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.train_depth_cnn import PeopleLabels, cap_pixels, screens
from shoumen.perception.depth_cnn import load_detector
from shoumen.perception.ego_depth import EGO
from shoumen.perception.head_camera import CameraMount, rotation_from_xyzw
from shoumen.perception.people import PitchPeople


def pixels(xyz):
    """Return optical pixel coordinates, with unsupported / out-of-view points omitted."""
    fx, fy, cx, cy = EGO.intrinsics
    x, y, z = xyz.tolist()
    if z <= .1:
        return None
    u, v = x * fx / z + cx, y * fy / z + cy
    return [round(u, 2), round(v, 2)] if 0 <= u < EGO.width and 0 <= v < EGO.height else None


def classify(pred, ok, xyz, heads, present):
    distance = (pred - xyz).norm(dim=-1)
    hit = (distance <= .05) & ok
    near = ((pred[:, None] - heads).norm(dim=-1) < .15) & present
    # A point close to the real ball cannot also be counted as a head confusion.
    return torch.stack((hit, ok & ~hit & near.any(-1), ~ok), -1)


def overlay(depth, xyz, scene, camera, orientation):
    mixed = depth.float().clone()
    heads = scene.head_centers()[..., :3]
    optical = (heads - camera[:, None]) @ rotation_from_xyzw(orientation)
    scene.render(mixed, camera, orientation)
    occluded = scene.occluded.flatten(1).gather(1, cap_pixels(xyz)[-1])
    labels = PeopleLabels(scene.active, torch.zeros_like(scene.active), occluded)
    return mixed, optical, screens(mixed, xyz, labels)[3]


def score(mask, statuses):
    """Compare only the same received, visible frames, not incomparable populations."""
    rows = statuses[mask]
    hit, head, miss = rows.sum(0).tolist()
    return dict(frames=len(rows), localized5=hit, near_head=head, missed=miss,
                other=len(rows)-hit-head-miss)


def pack(frame):
    # Quantize only the displayed depth. Every measurement uses the original floats.
    z = torch.nan_to_num(frame.float()).clamp(0., 6.)
    return base64.b64encode((z * 42.5).round().byte().numpy().tobytes()).decode()


@torch.inference_mode()
def inspect(args):
    d = torch.load(args.frames, map_location="cpu", weights_only=True, mmap=True)
    if d.get("people", False) or d.get("people_active") is not None:
        raise ValueError("Expected a clean archive to replay the same frames with walkers")
    if d.get("ego_timing", "standard") != "standard" or EGO.hz != 10:
        raise ValueError("Use a standard 10 Hz depth archive for this diagnostic")
    z, label, received = d["depth"], d["optical_label"], d["received"]
    t, n = z.shape[:2]
    if z.shape != (t, n, EGO.height, EGO.width) or label.shape != (t, n, 3) or received.shape != (t, n):
        raise ValueError("Inconsistent ToF archive shapes")
    calibration = sha256(args.calibration.read_bytes()).hexdigest()
    if d["calibration_sha256"] != calibration:
        raise ValueError("Mismatched camera calibration")
    mount = CameraMount.from_json(args.calibration)
    # Legacy archives contain no absolute extrinsics. Use a fixed nominal
    # standing camera for the distractors; the recorded ball labels are unchanged.
    camera = (torch.tensor(mount.translation_m) + torch.tensor([.2, 0., .395])).repeat(n, 1)
    orientation = torch.tensor(mount.optical_to_base_xyzw).repeat(n, 1)
    scene = PitchPeople(torch.zeros(n, 3), args.seed)
    scene.walking = scene.record_occlusion = True
    scene.reset(torch.arange(n))
    present = scene.layout[..., 0] > 0
    detectors, sources = [], []
    for path in (args.baseline, args.candidate):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        detector = load_detector(ck.get("detector", ck), "cpu", calibration)
        sources.append(dict(sha256=sha256(path.read_bytes()).hexdigest(), threshold=detector.threshold))
        detectors.append(detector)
    # axes: time, pitch, clear/walk, baseline/candidate, hit/head/miss
    status = torch.empty(t, n, 2, 2, 3, dtype=torch.bool)
    marks = torch.zeros(t, n, 2, 2, 3)
    visible = torch.zeros(t, n, 2, dtype=torch.bool)
    heads = torch.empty(t, n, 2, 3)
    for i in range(t):
        clear = z[i].float()
        visible[i, :, 0] = screens(clear, label[i])[3]
        mixed, heads[i], visible[i, :, 1] = overlay(clear, label[i], scene, camera, orientation)
        for arm, img in enumerate((clear, mixed)):
            for k, detector in enumerate(detectors):
                result = [detector(batch) for batch in img.split(64)]
                pred, ok = (torch.cat(col) for col in list(zip(*result))[:2])
                marks[i, :, arm, k] = torch.where(ok[:, None], pred, 0.)
                status[i, :, arm, k] = classify(pred, ok, label[i], heads[i], present & bool(arm))
    common = received & visible.all(-1)
    blocked = received & visible[..., 0] & ~visible[..., 1]
    figures = [[score(common, status[:, :, arm, k]) for k in range(2)] for arm in range(2)]
    old, new = status[:, :, 1].unbind(2)
    correct_old, correct_new = old[..., 0], new[..., 0]
    gained = common & ~correct_old & correct_new
    lost = common & correct_old & ~correct_new
    report = dict(seed=d["seed"], walker_seed=args.seed, scenes=n, hz=EGO.hz, sources=sources,
                  clear=figures[0], walking=figures[1], blocked=int(blocked.sum()),
                  gained=int(gained.sum()), lost=int(lost.sum()), calibration_sha256=calibration)
    clips = []
    for title, candidates in (("避开人头", gained & old[..., 1]), ("新增漏检", lost & new[..., 2]),
                              ("仍然认错", common & new[..., 1]), ("行人遮挡", blocked),
                              ("两版都准", common & correct_old & correct_new)):
        if not candidates.any():
            continue
        lane = int(candidates.sum(0).argmax())
        frames = []
        # Isolate one pitch with the same deterministic pose as in scoring.
        section = slice(lane, lane+1)
        one = PitchPeople(torch.zeros(1, 3), args.seed)
        one.walking = True
        one.layout.copy_(scene.layout[section])
        for i in range(t):
            image = z[i, section].float().clone()
            one.render(image, camera[section], orientation[section])
            def marker(arm, k):
                hit, head, miss = status[i, lane, arm, k].tolist()
                return dict(point=pixels(marks[i, lane, arm, k]), hit=hit, head=head, miss=miss)
            frames.append(dict(clear=pack(z[i, lane]), mixed=pack(image[0]), ball=pixels(label[i, lane]),
                               heads=[pixels(a) for a in heads[i, lane, present[lane]]],
                               received=bool(received[i, lane]), visible=visible[i, lane].tolist(),
                               markers=[marker(0, 0), marker(1, 0), marker(1, 1)]))
        clips.append(dict(name=title, lane=lane, start=int(candidates[:, lane].nonzero()[0, 0]), frames=frames))
    if not common.any() or not clips:
        raise ValueError("No usable paired ball frames")
    return report, clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("frames", "baseline", "candidate", "calibration", "out-dir"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=8402)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report, clips = inspect(args)
    print(json.dumps(report, indent=2), flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "walkers.json").write_text(json.dumps(report, indent=2))
    template = Path(__file__).with_name("walkers.html").read_text(encoding="utf-8")
    data = json.dumps(dict(report=report, clips=clips), separators=(",", ":"), allow_nan=False)
    (args.out_dir / "Walkers.html").write_text(template.replace("__DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
