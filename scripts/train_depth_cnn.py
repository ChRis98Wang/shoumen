"""Train a single-channel depth heatmap in CUDA and check independent shots."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import NamedTuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shoumen.ego_clock import PREDICTOR_TIMING
from shoumen.perception.depth_cnn import DepthCNN, NeuralBallDetector, STRIDE, map_pixel, walker_metadata
from shoumen.perception.ego_depth import EGO, DepthBallDetector
from shoumen.soccer.shooting import BALL


class PeopleLabels(NamedTuple):
    active: torch.Tensor
    no_ball: torch.Tensor
    cap_occluded: torch.Tensor
    heads: torch.Tensor | None = None


def load(path, *, device="cuda", require_people=False, walking_people=False):
    d = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if d.get("ego_timing", "standard") != PREDICTOR_TIMING:
        raise ValueError(f"Collect CNN frames using timing {PREDICTOR_TIMING}")
    if d.get("walking_people", False) != walking_people or (walking_people and not d.get("people")):
        raise ValueError("Use the same --walking-people setting for collection and CNN training on every split")
    require_people = require_people or walking_people
    t, n = d["depth"].shape[:2]
    labels = None
    fields = ("people_active", "no_ball", "cap_occluded")
    if require_people or d.get("people", False) or any(key in d for key in fields):
        if any(key not in d or d[key].dtype != torch.bool or d[key].shape != shape
               for key, shape in zip(fields, ((n,), (n,), (t, n, 9)))):
            raise ValueError("Collect --people data with scene flags and nine occlusion flags per frame")
        if require_people and (not d["no_ball"].any() or (d["no_ball"] & ~d["people_active"]).any()
                               or not (d["people_active"] & ~d["no_ball"]).any()):
            raise ValueError("--people requires populated scenes both with a ball and without one")
        heads = None
        if walking_people:
            walker_metadata(d)
            if ("head_optical" not in d or d["head_optical"].shape != (t, n, 2, 3)
                    or not d["head_optical"].isfinite().all()):
                raise ValueError("Recollect walking frames with two optical head labels per pitch")
            heads = d["head_optical"].flatten(0, 1).to(device)
        labels = PeopleLabels(d["people_active"].repeat(t).to(device), d["no_ball"].repeat(t).to(device),
                              d["cap_occluded"].flatten(0, 1).to(device), heads)
    frames = (d["depth"].flatten(0, 1).to(device), d["optical_label"].reshape(-1, 3).to(device),
              d["received"].flatten().to(device), d["seed"], d["calibration_sha256"])
    if walking_people:
        # A foreground person may be another walker occluding the projected head.
        # Require measured depth support at this head's range before mining it.
        heads = labels.heads
        points = heads.flatten(0, 1)
        index = cap_pixels(points)[-1].reshape(len(heads), -1)
        patch = frames[0].flatten(1).gather(1, index).view(*heads.shape[:2], 9).float()
        face = heads[..., 2] * (1 - BALL.radius / heads.norm(dim=-1).clamp_min(.1))
        visible = ((patch - face[..., None]).abs() < .080).sum(-1) >= 4
        labels = labels._replace(heads=heads.masked_fill(~visible[..., None], 0.))
    return frames if labels is None else (*frames, labels)


def cap_pixels(xyz):
    """Share the nine central cap pixels between optical supervision and occlusion capture."""
    fx, fy, cx, cy = EGO.intrinsics
    x, y, z = xyz.unbind(1)
    u = x * fx / z.clamp_min(.1) + cx
    v = y * fy / z.clamp_min(.1) + cy
    radius = fx * BALL.radius / z.clamp_min(.1)
    offset = radius[:, None] * z.new_tensor([-.33, 0., .33])
    col = (u[:, None] + offset).round().long().clamp(0, EGO.width-1)
    row = (v[:, None] + offset).round().long().clamp(0, EGO.height-1)
    return u, v, radius, (row[:, :, None] * EGO.width + col[:, None, :]).flatten(1)


def screens(depth, xyz, people=None):
    """Optical labels for supervision/scoring only. Require observed central cap support."""
    u, v, radius, index = cap_pixels(xyz)
    z = xyz[:, 2]
    patch = depth.flatten(1).gather(1, index).float()
    cap = z - BALL.radius * z / xyz.norm(dim=-1).clamp_min(.1)
    in_view = (z > .35) & (z < 5.1) & (u >= 0) & (u < EGO.width) & (v >= 0) & (v < EGO.height)
    support = (patch - cap[:, None]).abs() < .080
    absent = (z < .12) | (u < -1.5*radius) | (u > EGO.width+1.5*radius) | (v < -1.5*radius) | (v > EGO.height+1.5*radius)
    if people is not None:
        # Nearby heads can pass the depth tolerance. Do not label those pixels as ball.
        support &= ~people.cap_occluded
        in_view &= ~people.no_ball
        absent |= people.no_ball
    visible = in_view & (support.sum(1) >= 4)
    return u, v, radius, visible, absent


def supervision(data, model):
    z, xyz = data[:2]
    people = data[5] if len(data) > 5 else None
    u, v, radius, usable, absent = screens(z, xyz, people)
    h, w = model.output_hw
    sy, sx = torch.meshgrid(torch.arange(h, device=z.device), torch.arange(w, device=z.device), indexing="ij")
    if model.pooled:
        sx, sy = (sx+.5)*(EGO.width/w)-.5, (sy+.5)*(EGO.height/h)-.5
        wx, wy = (.42*radius).clamp(6., 12.), (.42*radius).clamp(4., 12.)
    else:
        sx, sy = sx*STRIDE, sy*STRIDE
        wx = wy = (.42 * radius).clamp(3.1, 11.)
    r2 = ((sx-u[:, None, None])/wx[:, None, None]).square() + ((sy-v[:, None, None])/wy[:, None, None]).square()
    target = torch.exp(-.5*r2) * usable[:, None, None]
    rows = usable | absent
    if people is not None:
        rows &= data[2]
    return target.half(), rows.nonzero().flatten()


def corrupted(depth, gen, factor):
    """Extra holes and range-dependent noise on top of the nominal randomized sensor."""
    keep = torch.rand(depth.shape, device=depth.device, generator=gen) > .10 * factor
    err = torch.randn(depth.shape, device=depth.device, generator=gen)
    sigma = .002 + .001 * depth.square()
    return torch.where((depth > 0.) & keep, (depth + factor*sigma*err).clamp(.25, 6.), 0.)


def heatmap_loss(logits, gt, pooled, heads=None, occluded=None):
    prob = logits.sigmoid()
    positive = gt * (1-prob).square() * F.softplus(-logits)
    negative = (1-gt).pow(4) * prob.square() * F.softplus(logits)
    if heads is None:
        return (24 * positive + negative).mean()
    # Only visible balls generate a positive target. Preserve their peak and
    # neighbourhood even if a walking head is adjacent on the pooled grid.
    positive = positive * (1. + occluded[:, None, None].float())
    eligible = negative.masked_fill(gt >= .01, 0.)
    hardest = F.max_pool2d(eligible[:, None], 3, 1, 1).flatten(1)
    u, v = cap_pixels(heads.flatten(0, 1))[:2]
    col, row = map_pixel(u.round().long().clamp(0, EGO.width-1), v.round().long().clamp(0, EGO.height-1), pooled)
    index = (row * logits.shape[-1] + col).view(*heads.shape[:2])
    peaks = hardest.gather(1, index).masked_fill(heads[..., 2] <= 0., 0.)
    return (24 * positive + negative).mean() + 2. * peaks.sum() / logits.numel()


def fit(data, args):
    depth = data[0]
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=depth.device).manual_seed(args.seed)
    model = DepthCNN(pooled=not args.native_resolution).to(device=depth.device, memory_format=torch.channels_last)
    target, rows = supervision(data, model)
    people = data[5] if len(data) > 5 else None
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    initial = [p.detach().clone() for p in model.parameters()]
    losses = []
    for step in range(args.steps):
        idx = rows[torch.randint(len(rows), (args.batch,), generator=gen, device=depth.device)]
        images = depth[idx].float()
        if step % 2:
            images = corrupted(images, gen, 1.)
        gt = target[idx].float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=depth.is_cuda):
            logits, _ = model(model.prepare(images[:, None]).contiguous(memory_format=torch.channels_last))
        if people is not None and people.heads is not None:
            loss = heatmap_loss(logits.float(), gt, model.pooled, people.heads[idx], people.cap_occluded[idx].any(-1))
        else:
            loss = heatmap_loss(logits.float(), gt, model.pooled)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
        if step % 100 == 0:
            print(step, float(loss.detach()), flush=True)
    for p, before in zip(model.parameters(), initial, strict=True):
        if not p.grad.isfinite().all() or not p.isfinite().all() or torch.equal(p, before):
            raise RuntimeError("Invalid CNN gradient or no update")
    return model.eval().requires_grad_(False), torch.stack(losses).tolist()


@torch.no_grad()
def score(data, model, thresholds, noise):
    d, xyz, received = data[:3]
    gen = torch.Generator(device=d.device).manual_seed(321 + data[3])
    people = data[5] if len(data) > 5 else None
    *_, visible, absent = screens(d, xyz, people)
    visible &= received
    absent &= received
    dets = {"geometry": DepthBallDetector(d.device)}
    dets.update({str(t): NeuralBallDetector(model, t) for t in thresholds})
    preds = {k: [] for k in dets}
    for frame in d.split(128):
        z = frame.float()
        if noise:
            z = corrupted(z, gen, 1.)
        for name, detector in dets.items():
            point, good = detector(z)[:2]
            preds[name].append((point, good))
    report = dict(visible=int(visible.sum()), absent=int(absent.sum()), frames=len(d),
                  unavailable=int((~received).sum()))
    for name, values in preds.items():
        pos, valid = [torch.cat(g) for g in zip(*values)]
        err = (pos-xyz).norm(dim=-1)
        ok = visible & valid
        hits = ok & (err <= .05)
        report[name] = dict(localized5=int(hits.sum()), missed=int((visible & ~valid).sum()),
                            outlier=int((ok & ~hits).sum()), false_alarm=int((absent & valid).sum()),
                            median_cm=float(100*err[ok].median()) if ok.any() else None,
                            p90_cm=float(100*err[ok].quantile(.9)) if ok.any() else None)
        if people is not None:
            groups = {}
            masks = {f"{who}_{kind}": active & lanes & received
                     for who, active in (("people", people.active), ("clear", ~people.active))
                     for kind, lanes in (("no_ball", people.no_ball), ("shot", ~people.no_ball))}
            if people.heads is not None:
                masks["people_partial_shot"] = masks["people_shot"] & visible & people.cap_occluded.any(-1)
                seen = people.heads[..., 2] > 0.
                near = ((pos[:, None] - people.heads).norm(dim=-1) < .15) & seen
                head_error = valid & (err > .05) & near.any(1)
            for scene, mask in masks.items():
                positives, negatives = int((mask & visible).sum()), int((mask & absent).sum())
                localized = int((mask & hits).sum())
                false = int((mask & absent & valid).sum())
                groups[scene] = dict(
                    received=int(mask.sum()), visible=positives, absent=negatives,
                    localized5=localized, recall5=localized / positives if positives else None,
                    false_alarm=false, false_alarm_rate=false / negatives if negatives else None)
                if people.heads is not None:
                    groups[scene].update(head_visible=int((mask & seen.any(1)).sum()),
                                         near_head=int((mask & head_error).sum()))
            report[name]["by_scene"] = groups
    return report


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    walking = getattr(args, "walking_people", False)
    args.people = args.people or walking
    data = load(args.train, require_people=args.people, walking_people=walking)
    if not args.people and len(data) > 5:
        raise ValueError("Use --people to train and validate a detector on human distractors")
    train_seed, calibration = data[3:5]
    model, curve = fit(data, args)
    del data
    val = load(args.validation, require_people=args.people, walking_people=walking)
    if val[3] == train_seed or val[4] != calibration:
        raise ValueError("Choose independent validation shots with the training calibration")
    # With hard negatives the optimum may be above the legacy search ceiling.
    # Select only on the independent validation seed. Keep the old sweep intact.
    thresholds = (.15, .30, .50, .60, .70, .80, .90, .95) if args.people else (.15, .30, .50)
    val_rows = [score(val, model, thresholds, noisy) for noisy in (False, True)]
    def utility(t):
        return sum(r[str(t)]["localized5"] - 3 * r[str(t)]["false_alarm"] for r in val_rows)
    best = max(thresholds, key=utility)
    path = args.out / "detector.pt"
    metadata = dict(people=args.people, walking_people=walking, ego_timing=PREDICTOR_TIMING)
    if walking:
        # Both datasets have already passed the recipe and geometry checks in load().
        metadata.update(walker_metadata())
    torch.save(dict(**metadata, protocol=model.protocol, model=model.state_dict(), threshold=best, seed=args.seed,
                    calibration_sha256=calibration, steps=args.steps), path)
    restored = DepthCNN(pooled=model.pooled).cuda().to(memory_format=torch.channels_last)
    restored.load_state_dict(torch.load(path, map_location="cuda", weights_only=True)["model"])
    restored.eval().requires_grad_(False)
    z = model.prepare(val[0][:32, None].float())
    torch.testing.assert_close(restored(z)[0], model(z)[0], atol=0, rtol=0)
    summary = dict(**metadata, protocol=model.protocol, input_hw=model.input_hw, steps=args.steps, batch=args.batch, command=sys.argv, train=train_seed, validation=val[3],
                   calibration_sha256=calibration, loss_curve=curve, threshold=best,
                   parameters=sum(p.numel() for p in model.parameters()), validation_rows=val_rows, tests={},
                   detector_sha256=sha256(path.read_bytes()).hexdigest())
    del val
    for file in args.test:
        test = load(file, require_people=args.people, walking_people=walking)
        if test[3] in (train_seed, summary["validation"], *summary["tests"]) or test[4] != calibration:
            raise ValueError("Invalid test split")
        summary["tests"][test[3]] = [score(test, restored, [best], noisy) for noisy in (False, True)]
        print(test[3], summary["tests"][test[3]], flush=True)
        del test
    (args.out/"report.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print("verified", best, summary["parameters"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--test", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--native-resolution", action="store_true", help="Reproduce the older native-resolution ablation")
    p.add_argument("--people", action="store_true", help="Require human distractor labels in all datasets")
    p.add_argument("--walking-people", action="store_true", help="Require walking people labels in all datasets")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=41)
    torch.set_num_threads(1)
    main(p.parse_args())
