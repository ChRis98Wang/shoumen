"""Train a single-channel depth heatmap in CUDA and check independent shots."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shoumen.perception.depth_cnn import DepthCNN, NeuralBallDetector, STRIDE
from shoumen.perception.ego_depth import EGO, DepthBallDetector
from shoumen.soccer.shooting import BALL


def load(path):
    d = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    return (d["depth"].flatten(0, 1).cuda(), d["optical_label"].reshape(-1, 3).cuda(),
            d["received"].flatten().cuda(), d["seed"], d["calibration_sha256"])


def screens(depth, xyz):
    """Optical labels for supervision/scoring only. Require observed central cap support."""
    fx, fy, cx, cy = EGO.intrinsics
    x, y, z = xyz.unbind(1)
    u = x * fx / z.clamp_min(.1) + cx
    v = y * fy / z.clamp_min(.1) + cy
    radius = fx * BALL.radius / z.clamp_min(.1)
    offset = radius[:, None] * z.new_tensor([-.33, 0., .33])
    col = (u[:, None] + offset).round().long().clamp(0, EGO.width-1)
    row = (v[:, None] + offset).round().long().clamp(0, EGO.height-1)
    index = row[:, :, None] * EGO.width + col[:, None, :]
    patch = depth.flatten(1).gather(1, index.flatten(1)).float()
    cap = z - BALL.radius * z / xyz.norm(dim=-1).clamp_min(.1)
    in_view = (z > .35) & (z < 5.1) & (u >= 0) & (u < EGO.width) & (v >= 0) & (v < EGO.height)
    visible = in_view & (((patch - cap[:, None]).abs() < .080).sum(1) >= 4)
    absent = (z < .12) | (u < -1.5*radius) | (u > EGO.width+1.5*radius) | (v < -1.5*radius) | (v > EGO.height+1.5*radius)
    return u, v, radius, visible, absent


def supervision(data, model):
    z, xyz = data[:2]
    u, v, radius, usable, absent = screens(z, xyz)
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
    return target.half(), (usable | absent).nonzero().flatten()


def corrupted(depth, gen, factor):
    """Extra holes and range-dependent noise on top of the nominal randomized sensor."""
    keep = torch.rand(depth.shape, device=depth.device, generator=gen) > .10 * factor
    err = torch.randn(depth.shape, device=depth.device, generator=gen)
    sigma = .002 + .001 * depth.square()
    return torch.where((depth > 0.) & keep, (depth + factor*sigma*err).clamp(.25, 6.), 0.)


def fit(data, args):
    depth = data[0]
    torch.manual_seed(args.seed)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    model = DepthCNN(pooled=not args.native_resolution).cuda().to(memory_format=torch.channels_last)
    target, rows = supervision(data, model)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    initial = [p.detach().clone() for p in model.parameters()]
    losses = []
    for step in range(args.steps):
        idx = rows[torch.randint(len(rows), (args.batch,), generator=gen, device="cuda")]
        images = depth[idx].float()
        if step % 2:
            images = corrupted(images, gen, 1.)
        gt = target[idx].float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(model.prepare(images[:, None]).contiguous(memory_format=torch.channels_last))
        logits = logits.float()
        prob = logits.sigmoid()
        positive = gt * (1-prob).square() * F.softplus(-logits)
        negative = (1-gt).pow(4) * prob.square() * F.softplus(logits)
        loss = (24 * positive + negative).mean()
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
    gen = torch.Generator(device="cuda").manual_seed(321 + data[3])
    d, xyz, received = data[:3]
    *_, visible, absent = screens(d, xyz)
    visible &= received
    absent &= received
    dets = {"geometry": DepthBallDetector("cuda")}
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
    return report


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    data = load(args.train)
    train_seed, calibration = data[3:]
    model, curve = fit(data, args)
    del data
    val = load(args.validation)
    if val[3] == train_seed or val[4] != calibration:
        raise ValueError("Choose independent validation shots with the training calibration")
    thresholds = (.15, .30, .50)
    val_rows = [score(val, model, thresholds, noisy) for noisy in (False, True)]
    def utility(t):
        return sum(r[str(t)]["localized5"] - 3 * r[str(t)]["false_alarm"] for r in val_rows)
    best = max(thresholds, key=utility)
    path = args.out / "detector.pt"
    torch.save(dict(protocol=model.protocol, model=model.state_dict(), threshold=best, seed=args.seed,
                    calibration_sha256=calibration, steps=args.steps), path)
    restored = DepthCNN(pooled=model.pooled).cuda().to(memory_format=torch.channels_last)
    restored.load_state_dict(torch.load(path, map_location="cuda", weights_only=True)["model"])
    restored.eval().requires_grad_(False)
    z = model.prepare(val[0][:32, None].float())
    torch.testing.assert_close(restored(z)[0], model(z)[0], atol=0, rtol=0)
    summary = dict(protocol=model.protocol, input_hw=model.input_hw, steps=args.steps, batch=args.batch, command=sys.argv, train=train_seed, validation=val[3],
                   calibration_sha256=calibration, loss_curve=curve, threshold=best,
                   parameters=sum(p.numel() for p in model.parameters()), validation_rows=val_rows, tests={},
                   detector_sha256=sha256(path.read_bytes()).hexdigest())
    del val
    for file in args.test:
        test = load(file)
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
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=41)
    torch.set_num_threads(1)
    main(p.parse_args())
