"""Build a new 50 Hz predictor with no pretrained model. Run from the repository root."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shoumen.ego_clock import CAMERA_HZ, PLANNER_PREPARATION_STEPS, PREDICTOR_TIMING
from shoumen.timing import CONTROL_HZ, KEY_STEPS, PHYSICS_HZ

# Approximate mount published in experiment/ego-planner/docs/EGO_ASSETS.md.
# This is an example for simulation and does not calibrate a physical camera.
SIM_MOUNT = dict(translation_m=[0.230649, 0.000900, 0.083382], rotation_xyz_deg=[0., 0., 0.],
                 simulation_example=True)
SPLITS = ((1811, 1024), (1812, 384), (9311, 512), (9312, 512))


def stages(work, mount, *, people=False, walking_people=False):
    walk = ["--walking-people"] if walking_people else []
    flags = ["--people", *walk] if people or walking_people else []
    images = [work / f"depth_{seed}.pt" for seed, _ in SPLITS]
    for (seed, count), image in zip(SPLITS, images, strict=True):
        yield ["collect_ego_fusion.py", "--images", "--seed", seed, "--num-envs", count,
               "--calibration", mount, "--output", image, *flags]
    network, encoded = work / "network", work / "encoded"
    yield ["train_depth_cnn.py", "--train", images[0], "--validation", images[1], "--test", *images[2:],
           "--seed", 41, "--batch", 64, "--steps", 600, "--out", network, *flags]
    # The validation seed selects the CNN threshold only. It never trains the GRU.
    inputs = [images[0], *images[2:]]
    yield ["encode_depth_cnn.py", "--detector", network / "detector.pt", "--calibration", mount,
           "--sources", *inputs, "--out", encoded, *walk]
    yield ["fit_ego_fusion.py", "--train", encoded / images[0].name, "--test",
           *(encoded / p.name for p in images[2:]), "--seed", 41, "--batch", 256, "--steps", 300,
           "--out", work / "fit", *walk]


def publish(work, destination, *, people=False, walking_people=False):
    """Verify the actual saved bundle against the rollout loader before exposing it."""
    import torch

    from shoumen.perception.relative_track import RelativeTrack

    people = people or walking_people
    mount = work / "head_camera.json"
    model = work / "fit/fused.pt"
    report = json.loads((work / "fit/result.json").read_text())
    track = RelativeTrack(1, "cpu", model)
    if (not track.pooled or track.input_dim != 52 or track.sha256 != report["checks"]["fused"]["sha256"]
            or track.calibration_sha256 != sha256(mount.read_bytes()).hexdigest()):
        raise ValueError("Expected a matched pool32 CNN and 4x52 GRU")
    bundle = torch.load(model, map_location="cpu", weights_only=True)
    for stage in (bundle, bundle["detector"], report):
        if (stage.get("ego_timing", "standard") != PREDICTOR_TIMING or stage.get("people", False) != people
                or stage.get("walking_people", False) != walking_people):
            raise ValueError("Wrong timing or people augmentation in predictor, detector or GRU report")
    if people:
        detector = json.loads((work / "network/report.json").read_text())
        if (not detector.get("people") or detector.get("ego_timing") != PREDICTOR_TIMING
                or detector.get("walking_people", False) != walking_people
                or detector["detector_sha256"] != report["detector_sha256"]
                or detector["threshold"] != bundle["detector"]["threshold"]):
            raise ValueError("Mismatched people detector and GRU reports")
    if walking_people:
        from shoumen.perception.depth_cnn import walker_metadata

        walker_metadata(track.walker_metadata, report, detector)
    for seed, _ in SPLITS[2:]:
        if people:
            groups = detector["tests"][str(seed)][0][str(detector["threshold"])]["by_scene"]
            empty, shot = groups["people_no_ball"], groups["people_shot"]
            if not empty["absent"] or not shot["visible"]:
                raise ValueError(f"No usable held-out people examples for seed {seed}")
            print(f"Seed {seed}, people: no-ball false detections {empty['false_alarm']}/{empty['absent']}, "
                  f"ball localized within 5 cm {shot['localized5']}/{shot['visible']}")
        normal = report["heldout"][str(seed)]["normal"]
        if walking_people:
            partial = groups["people_partial_shot"]
            covered = normal["near_occluded"]
            print(f"Seed {seed}, no-ball frames detected near a head {empty['near_head']}/{empty['head_visible']}, "
                  f"partially visible ball within 5 cm {partial['localized5']}/{partial['visible']}, "
                  f"valid forecasts after occlusion {covered['valid']}/{covered['total']}")
        near = normal["near"]
        if not near["valid"]:
            raise ValueError(f"No valid held-out near-ball predictions for seed {seed}")
        print(f"Seed {seed}, near-ball forecasts {near['valid']}/{near['total']}, "
              f"median {near['fused']['median_cm']:.2f} cm, P90 {near['fused']['p90_cm']:.2f} cm")
    destination.mkdir(parents=True, exist_ok=True)
    # Stage on the target filesystem and install without overwriting any prior asset.
    with TemporaryDirectory(dir=destination) as td:
        for source, name in ((mount, "head_camera.json"), (model, "predictor.pt")):
            target = destination / name
            if name == "head_camera.json" and target.exists() and target.read_bytes() == source.read_bytes():
                continue
            temp = Path(td) / name
            temp.write_bytes(source.read_bytes())
            os.link(temp, target)
    print(f"Verified {destination / 'predictor.pt'} and matching {destination / 'head_camera.json'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("private/ego-50hz"), help="New predictor and paired camera")
    p.add_argument("--calibration", type=Path, help="Existing camera JSON. Bytes are preserved.")
    p.add_argument("--work-dir", type=Path, default=Path("runs") / datetime.now().strftime("ego-50hz-%Y%m%d-%H%M%S"),
                   help="New directory for datasets and reports. Allow 5 GiB at 10 Hz, 10 GiB at 25 Hz.")
    p.add_argument("--dry-run", action="store_true", help="Print all commands without writing or using a GPU")
    p.add_argument("--people", action="store_true", help="Collect people and no-ball scenes for the depth detector")
    p.add_argument("--walking-people", action="store_true", help="Train with walking people, no-ball and clear scenes")
    args = p.parse_args(argv)
    args.people |= args.walking_people
    work, output = args.work_dir, args.output_dir
    existing = output / "head_camera.json"
    source = args.calibration or next((f for f in (existing, Path("runs/calibration/head_camera.json"))
                                      if f.is_file()), None)
    if source is not None and not source.is_file():
        p.error(f"Missing camera calibration {source}")
    data = source.read_bytes() if source else (json.dumps(SIM_MOUNT) + "\n").encode()
    if existing.exists() and existing.read_bytes() != data:
        p.error(f"Camera already exists at {existing} with different bytes. Use a new --output-dir.")
    if (output / "predictor.pt").exists() and not args.dry_run:
        p.error("Refusing to overwrite predictor.pt. Use a new --output-dir.")
    if source and not args.dry_run:
        from shoumen.perception.head_camera import CameraMount
        try:
            CameraMount.from_json(source)
        except ValueError as exc:
            p.error(str(exc))
    if source is None or json.loads(data).get("simulation_example"):
        print("Simulation-only approximate T1 camera mount. Pass --calibration for a measured camera.")
    else:
        print(f"Using camera {source}")
    # A command preview must also work with a bare Python installation.
    expected = tuple(PLANNER_PREPARATION_STEPS + KEY_STEPS[i] for i in (3, 1, 2))
    offsets = "/".join(map(str, expected))
    print(f"Building pool32, 4x52 GRU, control steps {offsets}, timing {PREDICTOR_TIMING} "
          f"({CAMERA_HZ}/{CONTROL_HZ}/{PHYSICS_HZ} Hz), people={args.people}, "
          f"walking_people={args.walking_people}. Reports and raw data in {work}")
    mount = work / "head_camera.json"
    if not args.dry_run:
        from shoumen.ego_assets import check_robot
        from shoumen.perception.ego_depth import EGO
        from shoumen.perception.ego_fusion import FORECAST_STEPS

        if (CONTROL_HZ, PHYSICS_HZ) != (50, 500) or EGO.hz != CAMERA_HZ or FORECAST_STEPS != expected:
            p.error("Requires synchronized camera/Planner and prepared Keeper offsets at 50/500 Hz")
        from shoumen.lab_runtime import runtime_info

        runtime_info()
        check_robot()
        work.mkdir(parents=True, exist_ok=False)
        mount.write_bytes(data)
    for script, *options in stages(work, mount, people=args.people, walking_people=args.walking_people):
        command = [sys.executable, "-B", "-u", f"scripts/{script}", *map(str, options)]
        prefix = f"SHOUMEN_EGO_TIMING={PREDICTOR_TIMING} " if PREDICTOR_TIMING != "standard" else ""
        print(prefix + shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)
    if not args.dry_run:
        publish(work, output, people=args.people, walking_people=args.walking_people)


if __name__ == "__main__":
    main()
