"""Run and score paired frozen EGO first-shot fixtures under one timing profile."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shoumen.ego_assets import DEFAULT_CALIBRATION, DEFAULT_LOW_LEVEL, DEFAULT_PREDICTOR
from shoumen.ego_clock import EGO_TIMING
from shoumen.ego_motion import motion_summary, print_motion
from shoumen.ego_score import (
    ALL_SEEDS, N_ENVS, SEEDS, STEPS, axial_speed_groups, counts, difference,
    fixed_gap_action, goal_dimensions, require, score, stats,
)
from shoumen.learning.goal_curve import CURVE_PROFILE
from shoumen.soccer.goal_regions import GOAL_REGIONS, LEGACY_GOAL
from shoumen.soccer.shooting import GOAL_HEIGHT, GOAL_WIDTH


LAUNCHER = ROOT / "scripts/ego_planner.py"
GOAL = dict(goal_width_m=GOAL_WIDTH, goal_height_m=GOAL_HEIGHT)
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
    _write(seed_dir / f"{arm}_launch.json", dict(command=command, ego_timing=EGO_TIMING,
                                                checkpoint_sha256=_digest(checkpoint), curve_profile=CURVE_PROFILE, **GOAL))
    with (seed_dir / f"{arm}.log").open("x", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    analysis = capture / "analysis"
    score(capture, reference, analysis)
    audit = _read(analysis / "pair_checks.json")
    require(goal_dimensions(audit) == GOAL, f"{capture}: unexpected goal dimensions")
    require(audit["curve_profile"] == CURVE_PROFILE, f"{capture}: unexpected command curve profile")
    expected_gap = float(assets[assets.index("--fixed-gap-m") + 1]) if "--fixed-gap-m" in assets else None
    require(audit.get("fixed_gap_m") == expected_gap, f"{capture}: unexpected fixed-gap override")
    treatment = assets[assets.index("--people-ab-arm") + 1] if "--people-ab-arm" in assets else None
    require(audit.get("people_ab_arm") == treatment and audit["walking_people"] == ("--walking-people" in assets),
            f"{capture}: unexpected people mode")
    required = {"pos", "vel", "spin", "first_image_features", "obs", "_sensor_bias", "_action_delay", "_gain",
                "steps", "scale", "sigma", "rect", "holes", "miss", "curve_profile", *GOAL}
    if "--people" in assets:
        required.add("people_layout")
    if treatment == "people":
        required.remove("first_image_features")
        required.update(("first_proprioception", "no_people_image", "no_people_detection"))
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
    geometry = goal_dimensions(pairs[0][0]) if pairs else None
    profile = pairs[0][0].get("curve_profile", "legacy") if pairs else None
    for old, new in pairs:
        require(goal_dimensions(old) == goal_dimensions(new) == geometry, "Different goal dimensions across paired shots")
        require(old.get("curve_profile", "legacy") == new.get("curve_profile", "legacy") == profile,
                "Different command curve profiles across paired shots")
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


PAIRED_METRICS = (
    "first_ready_ms", "submit_wait_ms", "key_minus_empty_ms", "abs_estimate_minus_empty_ms",
    "arrival_minus_empty_ms", "target_to_empty_yz_m", "mid_to_empty_at_cross_m",
)


def people_pair(seed, clear, people):
    """Only frames delivered by the earlier decision can explain a change of first action."""
    cutoff = min(r["submit_ms"] if r["submit_ms"] is not None else r["end_decision_ms"] for r in (clear, people))
    frames = [f for f in people["people_frames"] if f["available_ms"] <= cutoff]
    a, b = clear["submit_ms"], people["submit_ms"]
    both = a is not None and b is not None
    fields = ("outcome", "conservative_save", "goal", "touch_before_goal", "then_goal", "unresolved",
              "submit_ms", "command_direction", "skill_name", "direction_correct", "gate")

    def arm(row):
        return {k: row[k] for k in fields} | {k: row.get(k) for k in PAIRED_METRICS}

    return dict(
        seed=seed, lane=clear["lane"], empty_on_target=clear["empty_on_target"], people_count=people["people_count"],
        **goal_dimensions(clear), curve_profile=clear.get("curve_profile", "legacy"),
        empty_goal_region=clear.get("empty_goal_region"),
        cutoff_ms=cutoff, eligible_people_frames=len(frames), exposed=bool(frames), frames=frames,
        clear=arm(clear), people=arm(people),
        submit_delta_ms=difference(b, a),
        direction_changed=(clear["command_direction"] != people["command_direction"]) if both else None,
        skill_changed=(clear["skill_name"] != people["skill_name"]) if both else None,
        save_lost=clear["conservative_save"] and not people["conservative_save"],
        save_gained=people["conservative_save"] and not clear["conservative_save"],
        goal_added=people["goal"] and not clear["goal"], goal_avoided=clear["goal"] and not people["goal"],
        commit_lost=a is not None and b is None, commit_gained=b is not None and a is None,
    )


def _paired_stats(committed, metric):
    """Use the same observable shots in both arms, even for censored arrival times."""
    def value(arm):
        # Original people_pairs.json did not store this directly.
        if metric == "submit_wait_ms":
            return difference(arm["submit_ms"], arm["first_ready_ms"])
        return arm.get(metric)

    observed = ((value(p["clear"]), value(p["people"])) for p in committed)
    matched = [(a, b) for a, b in observed if a is not None and b is not None]
    return dict(clear=stats(a for a, b in matched), people=stats(b for a, b in matched),
                delta=stats(b - a for a, b in matched))


def people_summary(pairs):
    def summarize(group):
        fields = ("save_lost", "save_gained", "goal_added", "goal_avoided", "commit_lost", "commit_gained",
                  "direction_changed", "skill_changed")
        result = {k: sum(bool(p[k]) for p in group) for k in fields}
        for arm in ("clear", "people"):
            result[arm] = {k: sum(bool(p[arm][k]) for p in group)
                           for k in ("conservative_save", "goal", "touch_before_goal", "then_goal", "unresolved")}
            result[arm]["committed"] = sum(p[arm]["submit_ms"] is not None for p in group)
            result[arm]["outcomes"] = dict(Counter(p[arm]["outcome"] for p in group))
        committed = [p for p in group if p["submit_delta_ms"] is not None]
        delta = [p["submit_delta_ms"] for p in committed]
        touches = [(p["clear"]["touch_before_goal"], p["people"]["touch_before_goal"]) for p in group]
        return dict(n=len(group), both_committed=len(delta), submit_delta_ms=stats(delta),
                    abs_submit_delta_ms=stats(abs(d) for d in delta),
                    touch_lost=sum(a is True and b is False for a, b in touches),
                    touch_gained=sum(a is False and b is True for a, b in touches),
                    commit_lost_by_gate=dict(Counter(p["people"]["gate"] for p in group if p["commit_lost"])),
                    paired={key: _paired_stats(committed, key) for key in PAIRED_METRICS}, **result)

    on = [p for p in pairs if p["empty_on_target"] is True]
    lost = [p for p in on if p["save_lost"]]
    return dict(all_on_target=summarize(on), exposed=summarize([p for p in on if p["exposed"]]),
                lost_saves=summarize(lost), exposed_lost_saves=summarize([p for p in lost if p["exposed"]]),
                by_goal_region={k: summarize([p for p in on if (p.get("empty_goal_region") or "unknown") == k])
                                for k in GOAL_REGIONS},
                unexposed=summarize([p for p in on if not p["exposed"]]),
                by_people_count={str(k): summarize([p for p in on if p["people_count"] == k])
                                 for k in sorted({p["people_count"] for p in on})},
                exposure="At least one valid human pixel after ToF holes and packet loss, delivered by the earlier "
                         "commit or final decision. Direction and time changes use shots with both commits.",
                submit_delta="People minus clear in milliseconds. Positive means later with people.",
                paired_metrics="Both committed and both values observed for each metric. Delta is people minus "
                               "clear per shot. Key and actual arrival offsets use each arm's own interception "
                               "plane on the unblocked path. Positive offsets mean late. Arrival requires the "
                               "front midpoint to reach within 10 cm of its target.",
                lost_save_rule="Clear saved, people did not confirm a save. Includes unresolved shots. "
                               "See people.outcomes for the exact breakdown.")


def _print_people(summary):
    for name in ("exposed", "exposed_lost_saves"):
        group = summary[name]
        key = group["paired"]["key_minus_empty_ms"]["delta"]
        print(f"{name} ({group['n']} on target)  commits lost/gained {group['commit_lost']}/{group['commit_gained']}, "
              f"touches lost/gained {group['touch_lost']}/{group['touch_gained']}, "
              f"people outcomes {group['people']['outcomes']}")
        if group["commit_lost"]:
            print(f"  Lost commits by gate {group['commit_lost_by_gate']}")
        if key["n"]:
            print(f"  Paired change in key offset (people minus clear)  median {key['median']} ms, "
                  f"P90 {key['p90']} ms, n={key['n']}")
        else:
            print("  No matched key offsets")


def _summarize_archive():
    parser = ArgumentParser(description="Review an existing people A/B archive without a GPU or checkpoints.")
    parser.add_argument("--summarize-people", required=True, type=Path, metavar="people_pairs.json")
    parser.add_argument("--output", type=Path, help="Optional new JSON file")
    args = parser.parse_args()
    raw = args.summarize_people.read_bytes()
    pairs = json.loads(raw)
    require(isinstance(pairs, list) and pairs, "Expected a non-empty people_pairs.json")
    geometry, profile = goal_dimensions(pairs[0]), pairs[0].get("curve_profile", "legacy")
    require(all(goal_dimensions(p) == geometry and p.get("curve_profile", "legacy") == profile for p in pairs),
            "Mixed goal dimensions or curve profiles in people archive")
    require(len({(p["seed"], p["lane"]) for p in pairs}) == len(pairs), "Duplicate seed/lane in people archive")
    summary = people_summary(pairs)
    print(f"Archived opening {geometry['goal_width_m']:.2f} x {geometry['goal_height_m']:.2f} m, {profile} curves")
    _print_people(summary)
    if args.output:
        _write(args.output, dict(**geometry, curve_profile=profile, source_sha256=sha256(raw).hexdigest(),
                                people_ab=summary))
        print(args.output)


def main():
    if any(arg.partition("=")[0] == "--summarize-people" for arg in sys.argv[1:]):
        return _summarize_archive()
    parser = ArgumentParser(description=__doc__, epilog="Offline review: --summarize-people people_pairs.json "
                                                         "[--output review.json]")
    people = parser.add_mutually_exclusive_group()
    people.add_argument("--people", action="store_true", help="Use identical mixed human distractors for both arms")
    people.add_argument("--people-ab", action="store_true",
                        help="Replay the same checkpoint and sensor draws on a clear pitch and with walking people")
    parser.add_argument("--walking-people", action="store_true", help="Use walking people in both arms with --people")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", type=Path, help="Required unless --people-ab uses the baseline for both arms")
    parser.add_argument("--candidate-gap-m", type=float,
                        help="Override the candidate's committed front-toe gap only (e.g. 0.22). "
                             "Use the same checkpoint for both arms to isolate this effect.")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", nargs="+", type=int, choices=ALL_SEEDS, default=SEEDS,
                       help="One or more distinct fixture seeds. Defaults to the original pair.")
    seeds.add_argument("--all-seeds", action="store_const", dest="seeds", const=ALL_SEEDS,
                       help="Run 8 seeds (202612220 through 202612227), each with 256 lanes.")
    parser.add_argument("--out-dir", required=True, type=Path, help="New output directory")
    parser.add_argument("--low-level-dir", type=Path, default=DEFAULT_LOW_LEVEL)
    parser.add_argument("--predictor", type=Path, default=DEFAULT_PREDICTOR)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--tof-profile", choices=("light", "full"),
                        help="ToF ramp at reset. Defaults to full (70%% heavy) for --people-ab, light otherwise.")
    args = parser.parse_args()
    args.tof_profile = args.tof_profile or ("full" if args.people_ab else "light")
    if args.people_ab:
        if args.candidate_gap_m is not None:
            parser.error("People A/B changes the scene only. Run --candidate-gap-m separately.")
        args.candidate = args.candidate or args.baseline
        args.walking_people = True
    elif args.candidate is None:
        parser.error("--candidate is required unless using --people-ab")
    if args.walking_people and not (args.people or args.people_ab):
        parser.error("--walking-people requires --people or --people-ab")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds would count the same fixtures twice")
    if args.candidate_gap_m is not None:
        try:
            fixed_gap_action(args.candidate_gap_m)
        except ValueError as exc:
            parser.error(str(exc))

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
    if args.people or args.people_ab:
        assets.append("--people")
    if args.walking_people:
        assets.append("--walking-people")
    candidate_assets = assets.copy()
    if args.people_ab:
        assets.extend(("--people-ab-arm", "clear"))
        candidate_assets.extend(("--people-ab-arm", "people"))
    if args.candidate_gap_m is not None:
        candidate_assets.extend(("--fixed-gap-m", str(args.candidate_gap_m)))
    hashes = {path: _digest(path) for path in (baseline, candidate)}
    if args.people_ab and hashes[baseline] != hashes[candidate]:
        parser.error("--people-ab requires identical checkpoint contents")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    old_shots, new_shots, per_seed = [], [], {}
    pairs = []
    for seed in args.seeds:
        seed_dir = out / str(seed)
        seed_dir.mkdir()
        old = _capture(seed_dir, seed, "baseline", baseline, assets)
        new = _capture(seed_dir, seed, "candidate", candidate, candidate_assets, seed_dir / "baseline")
        for path, digest in hashes.items():
            require(_digest(path) == digest, f"{path} changed during evaluation. Use frozen checkpoints.")
        per_seed[str(seed)] = compare(old, new)
        if args.people_ab:
            batch = [people_pair(seed, a, b) for a, b in zip(old, new, strict=True)]
            pairs.extend(batch)
            per_seed[str(seed)]["people_ab"] = people_summary(batch)
        old_shots.extend(old)
        new_shots.extend(new)

    total = compare(old_shots, new_shots)
    minimum = 240 * len(args.seeds) + 1
    require(total["baseline"]["empty_on_target_n"] >= minimum, f"Fewer than {minimum} verified on-target shots")
    report = dict(
        **GOAL, legacy_goal_m=LEGACY_GOAL, curve_profile=CURVE_PROFILE,
        on_target_by_goal_region={
            name: _on_target(old_shots, new_shots, lambda row: row.get("empty_goal_region", "unknown") == name)
            for name in GOAL_REGIONS
        },
        tof_profile=args.tof_profile, ego_timing=EGO_TIMING, seeds=args.seeds, candidate_gap_m=args.candidate_gap_m,
        baseline_sha256=hashes[baseline], candidate_sha256=hashes[candidate], walking_people=args.walking_people,
        per_seed=per_seed,
        all=total,
        motion=dict(baseline=motion_summary(old_shots, stats), candidate=motion_summary(new_shots, stats)),
        empty_on_target=_on_target(old_shots, new_shots, lambda row: True),
        fixed200=dict(
            cohort=f"First 200 lanes of seed {args.seeds[0]}, in launch order",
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
    if args.people_ab:
        report["people_ab"] = people_summary(pairs)
        _write(out / "people_pairs.json", pairs)
    _write(out / "comparison.json", report)
    result = report["empty_on_target"]
    print(f"{result['baseline']['n']} paired shots on target, clear goal {GOAL_WIDTH:.2f} x {GOAL_HEIGHT:.2f} m, {CURVE_PROFILE} curves")
    for arm in ("baseline", "candidate"):
        row = result[arm]
        print(f"{arm}: {row['conservative_save']} conservative saves, {row['goal']} goals, "
              f"{row['touch_before_goal']} touches before goal, {row['held_at_end']} holds at end, "
              f"{row['bilateral_before_goal']} bilateral contacts ({row['bilateral_100ms']} sustained for >=100 ms), "
              f"{row['fall']} falls, {row['unresolved']} unresolved")
        print_motion(report["motion"][arm])
    for name, region in report["on_target_by_goal_region"].items():
        a, b = region["baseline"], region["candidate"]
        if a["n"]:
            print(f"  {name} ({a['n']} on target)  saves {a['conservative_save']} -> {b['conservative_save']}, "
                  f"goals {a['goal']} -> {b['goal']}")
    print(out / "comparison.json")
    if args.people_ab:
        exposed = report["people_ab"]["exposed"]
        print(f"{exposed['n']} exposed on-target pairs, saves lost {exposed['save_lost']}, "
              f"gained {exposed['save_gained']}, goals added {exposed['goal_added']}, "
              f"avoided {exposed['goal_avoided']}, direction changes "
              f"{exposed['direction_changed']}/{exposed['both_committed']}")
        _print_people(report["people_ab"])
        print(out / "people_pairs.json")


if __name__ == "__main__":
    main()
