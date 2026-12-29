"""Turn measured optical frames into synchronized GRU examples. No optical labels are inputs."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shoumen.ego_clock import CAMERA_HZ, PREDICTOR_TIMING
from shoumen.perception.depth_cnn import CNN_PROTOCOL, load_detector, walker_metadata
from shoumen.perception.ego_depth import EGO
from shoumen.perception.ego_fusion import FORECAST_STEPS, fusion_layout, fused_history
from shoumen.perception.head_camera import CameraMount
from shoumen.perception.relative_memory import relative_measurement


def delivery_slots(t, delay):
    device = delay.device
    # The online queue accepts a frame due exactly on the tick (+10 ns tolerance).
    lag = ((delay.double() - 1e-8) * CAMERA_HZ).ceil().long()
    decision = torch.arange(2, t, device=device)[None, :, None]
    slot = decision - lag[:, None, None] + torch.arange(-3, 1, device=device)
    return slot, decision


def delivered_windows(samples, valid, delay):
    """Build the frozen predictor dataset at exposure cadence, starting at frame two."""
    t, n = samples.shape[:2]
    slot, decision = delivery_slots(t, delay)
    index = slot.clamp_min(0)
    rows = torch.arange(n, device=samples.device)[:, None, None]
    ages = ((decision - index) / CAMERA_HZ).masked_fill(slot < 0, -1.)
    return fused_history(samples[index, rows], ages, valid[index, rows] & (slot >= 0))


def occluded_windows(data):
    """Training weights only. Count person occlusion on received in-view exposures."""
    x, y, z = data["optical_label"].unbind(-1)
    fx, fy, cx, cy = EGO.intrinsics
    u, v = x * fx / z.clamp_min(.1) + cx, y * fy / z.clamp_min(.1) + cy
    in_view = (z > .35) & (z < 5.1) & (u >= 0) & (u < EGO.width) & (v >= 0) & (v < EGO.height)
    covered = data["received"] & in_view & data["cap_occluded"].any(-1) & ~data["no_ball"]
    slot, _ = delivery_slots(len(covered), data["delay"])
    rows = torch.arange(len(data["delay"]), device=slot.device)[:, None, None]
    return (covered[slot.clamp_min(0), rows] & (slot >= 0)).any(-1)


@torch.no_grad()
def encode(source, detector, calibration, out, *, device="cuda", walking_people=False):
    d = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    if tuple(d["forecast_steps"]) != FORECAST_STEPS or d.get("ego_timing", "standard") != PREDICTOR_TIMING:
        raise ValueError(f"Collect a fresh dataset at 50 Hz for {FORECAST_STEPS}")
    if d["calibration_sha256"] != sha256(calibration.read_bytes()).hexdigest():
        raise ValueError("Camera calibration mismatch")
    payload = torch.load(detector, weights_only=True, map_location="cpu")
    people = "people_active" in d
    if (payload.get("ego_timing", "standard") != PREDICTOR_TIMING or payload.get("people", False) != people
            or d.get("walking_people", False) != walking_people or payload.get("walking_people", False) != walking_people
            or (walking_people and not (people and d.get("people")))):
        raise ValueError("CNN and source must match the requested timing and people augmentation")
    if people and (d["use"][d["no_ball"]].any() or d["key"][d["no_ball"]].any()):
        raise ValueError("No-ball scenes must never supervise the GRU")
    recipe = walker_metadata(d, payload) if walking_people else {}
    cnn = load_detector(payload, device, d["calibration_sha256"])
    mount = CameraMount.from_json(calibration)
    t, n = d["depth"].shape[:2]
    readings = [cnn(b.to(device).float()) for b in d["depth"].flatten(0, 1).split(128)]
    xyz, ok, visual = (torch.cat(g).unflatten(0, (t, n)) for g in zip(*readings))
    ok &= d["received"].to(device)
    body = d["body"].to(device)
    q = body[..., 3:15] + d["stance"].to(device)
    geom = relative_measurement(xyz, q, body[..., :2], mount)
    raw = torch.cat((geom, body[..., 3:], visual), -1)
    x = delivered_windows(raw, ok, d["delay"].to(device)).cpu()
    if x.shape[:2] != d["y"].shape[:2]:
        raise ValueError("Forecast labels and exposure windows do not share a timeline")
    if not x.isfinite().all() or not x[..., 36:].any() or x[..., 36:][x[..., 7] == 0].any():
        raise ValueError("Bad CNN descriptor, visibility or padding")
    subset = {k: d[k] for k in ("seed", "nod", "rolling", "delay", "y", "use", "key", "pitch",
                                "calibration_sha256", "forecast_steps")}
    subset.update(x=x, people=people, walking_people=walking_people, ego_timing=PREDICTOR_TIMING,
                  protocol=CNN_PROTOCOL, layout=fusion_layout(cnn=True, pooled=cnn.model.pooled), detector=payload,
                  detector_sha256=sha256(detector.read_bytes()).hexdigest())
    if walking_people:
        subset.update(walker_occluded=occluded_windows(d), **recipe)
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        raise FileExistsError(out)
    torch.save(subset, out)
    print(out, tuple(x.shape), int(ok.sum()), "detections", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, nargs="+", required=True)
    p.add_argument("--walking-people", action="store_true", help="Require matching walking people data and CNN")
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--calibration", type=Path, default=ROOT / "runs/calibration/head_camera.json")
    args = p.parse_args()
    torch.set_num_threads(1)
    for src in args.sources:
        encode(src, args.detector, args.calibration, args.out / src.name, walking_people=args.walking_people)
