"""Run and score the two frozen EGO first-shot fixture pairs."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shoumen.ego_assets import DEFAULT_CALIBRATION, DEFAULT_LOW_LEVEL, DEFAULT_PREDICTOR
from shoumen.ego_clock import EGO_TIMING
from shoumen.ego_score import N_ENVS, SEEDS, STEPS, axial_speed_groups, counts, require, score


LAUNCHER = ROOT / "scripts/ego_planner.py"
SCORE_FIELDS = ("conservative_save", "goal", "touch_before_goal", "front_before_end",
                "bilateral_before_goal", "bilateral_100ms", "held_at_end", "fall", "unresolved")


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _capture(seed_dir, seed, arm, checkpoint, assets, reference=None):
    capture = seed_dir / arm
    command = [
        sys.executable, "-B", "-u", str(LAUNCHER), "play",
        "--checkpoint", str(checkpoint), "--seed", str(seed), "--out-dir", str(capture),
        *assets,
    ]
    if reference is not None:
        command.extend(("--reference", str(reference)))
    _write(seed_dir / f"{arm}_launch.json", dict(command=command, ego_timing=EGO_TIMING, checkpoint_sha256=_digest(checkpoint)))
    with (seed_dir / f"{arm}.log").open("x", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    analysis = capture / "analysis"
    score(capture, reference, analysis)
    audit = _read(analysis / "pair_checks.json")
    required = {"pos", "vel", "spin", "first_image_features", "obs", "_sensor_bias", "_action_delay", "_gain",
                "steps", "scale", "sigma", "rect", "holes", "miss"}
    if "--people" in assets:
        required.add("people_layout")
    require(audit["A_rng_archive_checked_decisions"] == STEPS and required <= set(audit["empty_fixture_exact_fields"]),
            f"{capture}: incomplete fixture or A replay")
    if reference is not None:
        require(audit["candidate_against_baseline_rng_decisions"] == STEPS
                and len(audit["baseline_settled_exact_fields"]) == 9, f"{capture}: incomplete candidate replay")
    rows = _read(analysis / "shots.json")["A"]
    require([row["lane"] for row in rows] == list(range(1, N_ENVS + 1)), f"{capture}: invalid lane coverage")
    require(not any(row["invalid"] or row["capture_censored"] for row in rows), f"{capture}: invalid or censored lane")
    return rows


def compare(baseline, candidate):
    pairs = list(zip(baseline, candidate, strict=True))
    for old, new in pairs:
        require(all(old[k] == new[k] for k in ("lane", "empty_on_target", "target_yz_m", "empty_goal_ms")),
                f"Different shot or empty reference in lane {old['lane']}")
    on_target = [(old, new) for old, new in pairs if old["empty_on_target"] is True]
    delta = {}
    for field in SCORE_FIELDS:
        only_candidate = sum(new[field] and not old[field] for old, new in on_target)
        only_baseline = sum(old[field] and not new[field] for old, new in on_target)
        delta[field] = dict(only_candidate=only_candidate, only_baseline=only_baseline,
                            delta=only_candidate - only_baseline)
    return dict(baseline=counts(baseline), candidate=counts(candidate), on_target_delta=delta)


def _on_target(baseline, candidate, predicate):
    return compare(
        [row for row in baseline if row["empty_on_target"] is True and predicate(row)],
        [row for row in candidate if row["empty_on_target"] is True and predicate(row)],
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--people", action="store_true", help="Use identical mixed human distractors for both arms")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path, help="New output directory")
    parser.add_argument("--low-level-dir", type=Path, default=DEFAULT_LOW_LEVEL)
    parser.add_argument("--predictor", type=Path, default=DEFAULT_PREDICTOR)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--tof-profile", choices=("light", "full"), default="light",
                        help="ToF ramp at reset. Full uses the final training mixture (70%% heavy).")
    args = parser.parse_args()

    baseline, candidate = args.baseline.resolve(), args.candidate.resolve()
    for path in (baseline, candidate, args.predictor, args.calibration):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
    if not args.low_level_dir.is_dir():
        parser.error(f"Directory does not exist: {args.low_level_dir}")
    assets = [
        "--low-level-dir", str(args.low_level_dir.resolve()),
        "--predictor", str(args.predictor.resolve()),
        "--calibration", str(args.calibration.resolve()),
        "--tof-profile", args.tof_profile,
    ]
    if args.people:
        assets.append("--people")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    hashes = {path: _digest(path) for path in (baseline, candidate)}
    old_shots, new_shots, per_seed = [], [], {}
    for seed in SEEDS:
        seed_dir = out / str(seed)
        seed_dir.mkdir()
        old = _capture(seed_dir, seed, "baseline", baseline, assets)
        new = _capture(seed_dir, seed, "candidate", candidate, assets, seed_dir / "baseline")
        for path, digest in hashes.items():
            require(_digest(path) == digest, f"{path} changed during evaluation. Use frozen checkpoints.")
        per_seed[str(seed)] = compare(old, new)
        old_shots.extend(old)
        new_shots.extend(new)

    total = compare(old_shots, new_shots)
    require(total["baseline"]["empty_on_target_n"] > 480, "Fewer than 481 verified on-target shots")
    report = dict(
        tof_profile=args.tof_profile, ego_timing=EGO_TIMING,
        per_seed=per_seed,
        all=total,
        empty_on_target=_on_target(old_shots, new_shots, lambda row: True),
        fixed200=dict(
            cohort=f"First 200 lanes of seed {SEEDS[0]}, in launch order",
            all=compare(old_shots[:200], new_shots[:200]),
            empty_on_target=_on_target(old_shots[:200], new_shots[:200], lambda row: True),
        ),
        split_on_target={
            key: _on_target(old_shots, new_shots, predicate)
            for key, predicate in (
                ("left", lambda row: row["shot_side"] == "left"),
                ("right", lambda row: row["shot_side"] == "right"),
                ("high", lambda row: row["high"]),
                ("low_left", lambda row: not row["high"] and row["shot_side"] == "left"),
                ("low_right", lambda row: not row["high"] and row["shot_side"] == "right"),
            )
        },
    )
    old_groups, new_groups = axial_speed_groups(old_shots), axial_speed_groups(new_shots)
    require(old_groups.keys() == new_groups.keys(), "Different shot speed bins")
    report["on_target_by_launch_axial_m_s"] = {
        name: _on_target(group, new_groups[name], lambda row: True)
        for name, group in old_groups.items()
    }
    if args.people:
        for present in (True, False):
            name = "people" if present else "clear_pitch"
            report["split_on_target"][name] = _on_target(old_shots, new_shots, lambda row: row["people"] == present)
    _write(out / "comparison.json", report)
    result = report["empty_on_target"]
    print(f"{result['baseline']['n']} paired shots on target")
    for arm in ("baseline", "candidate"):
        row = result[arm]
        print(f"{arm}: {row['conservative_save']} conservative saves, {row['goal']} goals, "
              f"{row['touch_before_goal']} touches before goal, {row['held_at_end']} holds at end, "
              f"{row['bilateral_before_goal']} bilateral contacts ({row['bilateral_100ms']} sustained for >=100 ms), "
              f"{row['fall']} falls, {row['unresolved']} unresolved")
    print(out / "comparison.json")


if __name__ == "__main__":
    main()
