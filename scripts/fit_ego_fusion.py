"""Train matched short-memory predictors and measure held-out pre-contact errors."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shoumen.ego_clock import PREDICTOR_TIMING
from shoumen.perception.depth_cnn import CNN_PROTOCOL, POOL32_PROTOCOL, walker_metadata
from shoumen.perception.ego_fusion import FORECAST_STEPS, FUSED_PROTOCOL, ProprioGRU, fusion_layout
from shoumen.perception.relative_memory import RelativePredictor, physical_forecast
from shoumen.perception.relative_track import PROTOCOL, RelativeTrack


def load(path, *, device="cuda", walking_people=False):
    data = torch.load(path, map_location=device, weights_only=True)
    cnn = data.get("protocol") == CNN_PROTOCOL
    pooled = cnn and (data.get("detector") or {}).get("protocol") == POOL32_PROTOCOL
    if (data.get("layout") != fusion_layout(cnn=cnn, pooled=pooled) or data.get("protocol") not in (FUSED_PROTOCOL, CNN_PROTOCOL)
            or data.get("ego_timing", "standard") != PREDICTOR_TIMING
            or data["forecast_steps"] != FORECAST_STEPS or data["x"].shape[-2:] != (4, 52 if cnn else 36)
            or (cnn and not data.get("detector"))):
        raise ValueError("Collect synchronized features and labels with collect_ego_fusion.py")
    if data.get("walking_people", False) != walking_people or (walking_people and not data.get("people")):
        raise ValueError("Use the same --walking-people setting for collection, encoding and GRU fitting")
    if cnn and (data["detector"].get("people", False) != data.get("people", False)
                or data["detector"].get("walking_people", False) != walking_people
                or data["detector"].get("ego_timing", "standard") != PREDICTOR_TIMING):
        raise ValueError("Detector and GRU data differ in timing or people augmentation")
    if walking_people:
        walker_metadata(data, data.get("detector") or {})
        if ("walker_occluded" not in data or data["walker_occluded"].dtype != torch.bool
                or data["walker_occluded"].shape != data["x"].shape[:2]):
            raise ValueError("Re-encode walking shots with matching occlusion windows")
    return data


def old_features(x):
    """Remove extra visual features for the paired ablation. Legacy input has 8 features."""
    if x.shape[-1] == 52:
        return x[..., :36]
    return torch.where(x[..., 7:8] > 0, x[..., :8], 0.)


def windows(data, miss):
    x = data["x"].flatten(0, 1).clone()
    if miss:
        # Lose the most recent detection, keeping measurements from the same exposure.
        x[:, -1, :3] = 0
        x[:, -1, 7] = 0
        x[:, -1, 36:] = 0
    y = data["y"].flatten(0, 1)
    prior, observed = physical_forecast(x[..., :8], FORECAST_STEPS)
    valid = data["use"].flatten(0, 1) & observed[:, None]
    return x, prior, y, valid


def fit(name, data, batches, seed, out, calibration, detector=None, *, walking_people=False, occluded=None):
    torch.manual_seed(seed)
    x, residual, mask = data
    recipe = walker_metadata(detector or {}) if walking_people and name == "fused" else {}
    if walking_people and (occluded is None or occluded.shape != x.shape[:1]):
        raise ValueError("Require one occlusion label per training window")
    fused = name == "fused"
    if not fused:
        x = old_features(x)
    with_body, with_cnn = x.shape[-1] >= 36, x.shape[-1] == 52
    model = (ProprioGRU(cnn=with_cnn) if with_body else RelativePredictor("gru", forecast_steps=FORECAST_STEPS)).to(x.device)
    optim = torch.optim.Adam(model.parameters(), lr=.001)
    start = {k: p.detach().clone() for k, p in model.named_parameters()}
    curve = []
    for indices in batches:
        predicted = model.residual(x[indices])
        error = F.smooth_l1_loss(predicted, residual[indices], beta=.03, reduction="none").mean(-1)
        eligible = mask[indices]
        weight = eligible.float()
        if walking_people:
            weight = weight * (1. + occluded[indices, None].float())
        loss = (error.masked_fill(~eligible, 0.) * weight).sum() / weight.sum().clamp_min(1)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        curve.append(loss.detach())
    for key, p in model.named_parameters():
        if p.grad is None or not p.isfinite().all() or torch.equal(p, start[key]):
            raise RuntimeError(f"No valid update to {key}")
    if fused:
        dw = model.encoder.weight_ih_l0.detach() - start["encoder.weight_ih_l0"]
        if any(not dw[:, group].abs().any() for group in (slice(8, 20), slice(20, 32), slice(32, 35))):
            raise RuntimeError("One or more proprioceptive input groups remained unused")
        if with_cnn and not dw[:, 36:].abs().any():
            raise RuntimeError("CNN descriptors did not contribute to GRU learning")
    pooled = with_cnn and detector["protocol"] == POOL32_PROTOCOL
    path = out / f"{name}.pt"
    torch.save(dict(model=model.state_dict(), optimizer=optim.state_dict(), variant="gru", seed=seed,
                    ego_timing=PREDICTOR_TIMING, people=walking_people or (detector or {}).get("people", False),
                    walking_people=walking_people,
                    updates=len(batches), forecast_steps=FORECAST_STEPS, calibration_sha256=calibration,
                    protocol=CNN_PROTOCOL if with_cnn else (FUSED_PROTOCOL if with_body else PROTOCOL),
                    layout=fusion_layout(cnn=with_cnn, pooled=pooled) if with_body else None,
                    detector=detector if with_cnn else None, **recipe), path)
    restored = RelativeTrack(1, x.device, path).predictor
    with torch.no_grad():
        torch.testing.assert_close(restored(x[:256])[0], model(x[:256])[0], rtol=0, atol=0)
    losses = torch.stack(curve).cpu()
    return restored, dict(parameters=sum(p.numel() for p in model.parameters()), reloaded=True,
                          start=float(losses[:10].mean()), finish=float(losses[-10:].mean()),
                          loss_curve=losses.tolist(), sha256=sha256(path.read_bytes()).hexdigest())


@torch.no_grad()
def score(data, models, miss):
    x, prior, y, valid = windows(data, miss)
    n, t = data["x"].shape[:2]
    keys = data["key"].flatten(0, 1)
    moving = data["nod"].repeat_interleave(t)[:, None]
    preds = {"physics": prior}
    for name, model in models.items():
        feats = x if name == "fused" else old_features(x)
        preds[name] = torch.cat([model(b)[0] for b in feats.split(2048)])
    errors = {name: (pred - y).norm(dim=-1) * 100 for name, pred in preds.items()}
    groups = {}
    masks = {"near": keys, "motion": keys & moving, "still": keys & ~moving}
    if data.get("walking_people"):
        covered = data["walker_occluded"].reshape(-1, 1)
        masks.update(near_occluded=keys & covered, near_unoccluded=keys & ~covered)
    for name, group in masks.items():
        keep = group & valid
        count = keep.reshape(n, -1).sum(1)
        row = {"valid": int(keep.sum()), "total": int(group.sum()), "shots": int((count > 0).sum())}
        groups[name] = row
        if row["valid"] == 0:
            continue
        for tag, err in errors.items():
            v = err[keep]
            row[tag] = dict(median_cm=v.median().item(), p90_cm=v.quantile(.9).item(),
                            hit5=float((v <= 5.).float().mean()))
        # Resample shots, not individual key times or windows from the same launch.
        delta = (errors["fused"] - errors["base"]).masked_fill(~keep, 0.)
        diff = (delta.reshape(n, -1).sum(1) / count.clamp_min(1))[count > 0]
        indices = torch.randint(len(diff), (1000, len(diff)), device=diff.device,
                                generator=torch.Generator(device=diff.device).manual_seed(1209))
        ci = diff[indices].mean(1).quantile(diff.new_tensor([.025, .975]))
        row["shot_mean_delta_cm"] = [float(ci[0]), float(diff.mean()), float(ci[1])]
    return groups


def run(args):
    walking = getattr(args, "walking_people", False)
    data, *tests = [load(p, walking_people=walking) for p in [args.train, *args.test]]
    seeds = [d["seed"] for d in [data, *tests]]
    if len(set(seeds)) != len(seeds) or any(d["calibration_sha256"] != data["calibration_sha256"] for d in tests):
        raise ValueError("Use independent shot seeds with matching calibration")
    if any(d["protocol"] != data["protocol"] or d.get("detector_sha256") != data.get("detector_sha256")
           or d.get("people", False) != data.get("people", False)
           for d in tests):
        raise ValueError("Train and test require identical sensor protocols and CNN weights")
    blocks, occlusion = [], []
    for miss in (False, True):
        x, prior, y, ok = windows(data, miss)
        keep = ok.any(-1)
        if miss:
            keep &= data["x"][:, :, -1, 7].flatten().bool()
        blocks.append((x[keep], (y - prior)[keep], ok[keep]))
        if walking:
            occlusion.append(data["walker_occluded"].flatten()[keep])
    train = tuple(torch.cat(t) for t in zip(*blocks))
    occluded = torch.cat(occlusion) if walking else None
    if not len(train[0]):
        raise ValueError("No usable training windows")
    args.out.mkdir(parents=True, exist_ok=False)
    batches = torch.randint(len(train[0]), (args.steps, args.batch), device="cuda",
                            generator=torch.Generator(device="cuda").manual_seed(args.seed))
    models, checks = {}, {}
    for name in ("base", "fused"):
        models[name], checks[name] = fit(name, train, batches, args.seed, args.out, data["calibration_sha256"],
                                         data.get("detector"), walking_people=walking, occluded=occluded)
        print(name, checks[name]["parameters"], checks[name]["finish"], flush=True)
    heldout = {}
    for test in tests:
        heldout[test["seed"]] = {key: score(test, models, miss) for key, miss in (("normal", False), ("miss", True))}
        print(test["seed"], heldout[test["seed"]]["normal"]["near"], flush=True)
    report = dict(ego_timing=PREDICTOR_TIMING, people=data.get("people", False), walking_people=walking,
                  protocol=data["protocol"], detector_sha256=data.get("detector_sha256"), train_seed=seeds[0], heldout=heldout, steps=args.steps, batch=args.batch,
                  fit_seed=args.seed, training_windows=len(train[0]), checks=checks, command=sys.argv,
                  data_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in [args.train, *args.test]})
    if walking:
        report.update(training_occluded_windows=int(occluded.sum()), **walker_metadata(data))
    (args.out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--walking-people", action="store_true", help="Require matching walking people datasets")
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    if args.steps < 2 or args.batch < 1:
        parser.error("Use at least two updates and a positive batch")
    torch.set_num_threads(1)
    run(args)
