"""Evaluate a frozen three-skill milestone on the paired CPU protocol."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shoumen.assets.asset import DEFAULT_URDF
from shoumen.timing import EPISODE_STEPS, PHYSICS_HZ
from shoumen.evaluate_skills import (
    CONTROL_HZ, MOTION_DURATION, SKILL_IDS, SKILL_NAMES, SkillCriteria, evaluate, summarize_side, verify_evaluation_output,
)
from shoumen.learning.imitation import imitation_mode_from, saved_imitation_identity, verify_imitation_identity
from shoumen.learning.reward_profiles import (
    FIFTY_HZ, policy_observation_dim, reward_provenance, saved_reward_identity, verify_keeper_evaluation,
    verify_reward_identity,
)


SEED = 2718
TRIALS = 8
SIDES = {"left": 1, "right": -1}
SKILLS = {SKILL_NAMES[skill]: skill for skill in SKILL_IDS}
CHECKPOINT_FILES = ("manifest.json", *(f"{name}.pt" for name in SKILLS))
CRITERIA = SkillCriteria()


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def asset_identity(urdf):
    contents = urdf.read_bytes()
    names = {mesh.attrib["filename"] for mesh in ET.fromstring(contents).iter("mesh")}
    mesh_hash = sha256()
    for name in sorted(names):
        mesh_hash.update(f"{name}\t{digest(urdf.parent / name)}\n".encode())
    return {"urdf_sha256": sha256(contents).hexdigest(), "meshes_sha256": mesh_hash.hexdigest()}


def milestone_hashes(checkpoint_dir):
    hashes = {}
    for name in CHECKPOINT_FILES:
        path = checkpoint_dir / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected a fixed regular file at {path}")
        hashes[name] = digest(path)
    return hashes


def validate_milestone(checkpoint_dir, asset):
    with (checkpoint_dir / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    entries = manifest["skills"]
    identity = saved_imitation_identity(manifest)
    reward = saved_reward_identity(manifest)
    if reward.get("reward_profile") == FIFTY_HZ:
        verify_keeper_evaluation(manifest, checkpoint_dir / "manifest.json")
    obs_dim = policy_observation_dim(manifest)
    if set(entries) != set(SKILLS):
        raise ValueError("The milestone manifest must describe sidestep, dive, and jump")
    for name, skill in SKILLS.items():
        entry = entries[name]
        checkpoint = checkpoint_dir / f"{name}.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        infos = saved.get("infos") or {}
        metadata = infos if infos.get("trainer") == "rsl_rl" else saved
        verify_imitation_identity(metadata, identity, checkpoint)
        verify_reward_identity(metadata, reward, checkpoint)
        if metadata.get("soft_landing") != manifest.get("soft_landing"):
            raise ValueError(f"Soft-landing metadata disagrees with {checkpoint.name}")
        fields = {"updates", "sample_steps", "seed"} | ({"rsl_updates", "rsl_sample_steps"} & entry.keys())
        if (entry["checkpoint"] != checkpoint.name
                or (metadata.get("skill_id"), metadata.get("obs_dim")) != (skill, obs_dim)
                or any(type(entry.get(field)) is not int or entry[field] != metadata.get(field) for field in fields)):
            raise ValueError(f"Milestone manifest disagrees with {checkpoint.name}")
        if min(entry["updates"], entry["sample_steps"]) <= 0 or entry["seed"] < 0:
            raise ValueError(f"Invalid training counters or seed for {checkpoint.name}")
        if metadata.get("urdf_sha256", asset["urdf_sha256"]) != asset["urdf_sha256"]:
            raise ValueError(f"URDF hash disagrees with {checkpoint.name}")

    counts = [entry["updates"] for entry in entries.values()]
    same_update = len(set(counts)) == 1
    target = manifest.get("steps_per_skill")
    complete = (manifest.get("complete") is True and type(target) is int and target > 0
                and all(entry["sample_steps"] >= target for entry in entries.values()))
    if (manifest.get("updates") != min(counts) or manifest.get("all_skills_at_update") is not same_update
            or not (same_update or complete or manifest.get("checkpoint_generation") == sum(counts))):
        raise ValueError("The manifest does not describe a committed generation")
    return {name: entry | identity | reward for name, entry in entries.items()}


def validate_report(report, entries=None):
    if (report.get("base_eval_seed") != SEED or report.get("randomize") is not True
            or report.get("physics_hz") != PHYSICS_HZ or report.get("episode_steps") != EPISODE_STEPS
            or report.get("control_hz") != CONTROL_HZ or report.get("skill_duration_s") != MOTION_DURATION
            or report.get("criteria") != asdict(CRITERIA) or set(report["skills"]) != set(SKILLS)):
        raise ValueError("Expected the three-skill randomized seed-2718 protocol")
    rows = {(row["skill"], row["side"]): row for row in report["table"]}
    if len(report["table"]) != 6 or set(rows) != {(name, side) for name in SKILLS for side in SIDES}:
        raise ValueError("Expected exactly six skill and direction summaries")

    seeds = {}
    identity = saved_imitation_identity(report)
    reward = saved_reward_identity(report)
    obs_dim = policy_observation_dim(report)
    for name, skill in SKILLS.items():
        result = report["skills"][name]
        metadata = result["checkpoint_metadata"]
        verify_imitation_identity(metadata, identity, f"{name} evaluation")
        verify_reward_identity(metadata, reward, f"{name} evaluation")
        if (result["status"] != "evaluated"
                or result.get("has_training_updates") is not True
                or (metadata["skill_id"], metadata["obs_dim"]) != (skill, obs_dim)):
            raise ValueError(f"Invalid evaluation for {name}")
        if entries and any(metadata[key] != entries[name][key] for key in ("updates", "sample_steps", "seed")):
            raise ValueError(f"Evaluation metadata disagrees with the manifest for {name}")
        if entries:
            verify_imitation_identity(metadata, saved_imitation_identity(entries[name]), f"{name} milestone evaluation")
            verify_reward_identity(metadata, saved_reward_identity(entries[name]), f"{name} milestone evaluation")
        episodes = result["episodes"]
        if len(episodes) != TRIALS * len(SIDES):
            raise ValueError(f"Expected 16 evaluated episodes for {name}")
        for side_index, (side, sign) in enumerate(SIDES.items()):
            trials = [episode for episode in episodes if episode["side"] == side]
            if sorted(ep["trial_per_side"] for ep in trials) != list(range(1, TRIALS + 1)):
                raise ValueError(f"Expected eight distinct trials for {name} {side}")
            for trial in trials:
                index = trial["trial_per_side"]
                seed = trial["episode_seed"]
                expected = int(np.random.SeedSequence([SEED, skill, index - 1, side_index]).generate_state(1)[0])
                if trial["side_sign"] != sign or seed != expected:
                    raise ValueError(f"Unexpected evaluation seed or direction for {name} {side} trial {index}")
                seeds[name, side, index] = seed
            summary = summarize_side(skill, sign, trials, CRITERIA)
            if any(rows[name, side][key] != value for key, value in summary.items()):
                raise ValueError(f"Summary disagrees with evaluated episodes for {name} {side}")
        if result.get("accepted") is not all(rows[name, side]["accepted"] for side in SIDES):
            raise ValueError(f"Acceptance disagrees with direction summaries for {name}")
    accepted = all(row["accepted"] for row in rows.values())
    if any(report.get(key) is not accepted for key in ("all_three_controllers_accepted",
                                                        "all_three_randomized_accepted")):
        raise ValueError("Overall acceptance disagrees with the evaluated skills")
    return seeds


def compare_reports(reference, current, reference_digest):
    count_fields = ("tracking_step_denominator", "completed_episodes", "recovered_episodes",
                    "motion_pass_episodes", "accepted_episodes")
    reference_rows = {(row["skill"], row["side"]): row for row in reference["table"]}
    table = []
    for row in current["table"]:
        name, side = row["skill"], row["side"]
        previous = reference_rows[name, side]
        pair = {"skill": name, "side": side}
        for label, report, metrics in (("reference", reference, previous), ("current", current, row)):
            metadata = report["skills"][name]["checkpoint_metadata"]
            pair[label] = {key: metadata[key] for key in ("updates", "sample_steps")}
            pair[label].update({key: metrics[key] for key in (
                "tracking_error_mean_m", "tracking_step_expected", *count_fields,
            )})
        delta = {key: row[key] - previous[key] for key in count_fields}
        before, after = previous["tracking_error_mean_m"], row["tracking_error_mean_m"]
        delta["tracking_error_mean_m"] = after - before if before is not None and after is not None else None
        pair["delta"] = delta
        table.append(pair)
    comparison = {"reference_report_sha256": reference_digest, "table": table}
    if "imitation_mode" in reference or "imitation_mode" in current:
        comparison.update(reference_imitation_mode=imitation_mode_from(reference),
                          current_imitation_mode=imitation_mode_from(current))
    if "reward_profile" in reference or "reward_profile" in current:
        comparison.update(reference_reward=reward_provenance(reference), current_reward=reward_provenance(current))
    return comparison


def publish(output, report):
    contents = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(contents.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def run(checkpoint_dir, output, *, references=(), urdf, workers):
    protected = [(checkpoint_dir / name).resolve() for name in CHECKPOINT_FILES] + [urdf.resolve()]
    protected.extend(reference.resolve() for reference in references)
    if output.resolve() in protected:
        raise ValueError("The report output must be separate from its inputs")
    asset = asset_identity(urdf)
    hashes = milestone_hashes(checkpoint_dir)
    entries = validate_milestone(checkpoint_dir, asset)
    metadata = next(iter(entries.values()))
    verify_evaluation_output(output, saved_imitation_identity(metadata), saved_reward_identity(metadata))

    inputs = {"checkpoint_sha256": hashes, "asset": asset}
    reference_seeds = []
    reference_reports = []
    for reference in references:
        contents = reference.read_bytes()
        previous = json.loads(contents)
        reference_seeds.append(validate_report(previous))
        reference_digest = sha256(contents).hexdigest()
        reference_reports.append((previous, reference_digest))
        reference_asset = previous.get("inputs", {}).get("asset")
        if reference_asset is not None and reference_asset != asset:
            raise ValueError(f"Reference {reference} used a different URDF or mesh set")
        inputs.setdefault("references", []).append({
            "report_sha256": reference_digest, "asset_verified": reference_asset is not None,
        })

    with redirect_stdout(sys.stderr):
        report = evaluate(checkpoint_dir, SKILL_IDS, urdf, seed=SEED, trials=TRIALS,
                          randomize=True, criteria=CRITERIA, workers=workers)
    seeds = validate_report(report, entries)
    if any(previous.get("evaluation_curve_profile", "legacy") != report.get("evaluation_curve_profile", "legacy")
           for previous, _ in reference_reports):
        raise ValueError("Evaluation command curves differ from a reference report")
    if any(seeds != paired for paired in reference_seeds):
        raise ValueError("Evaluation seeds differ from a reference report")
    if hashes != milestone_hashes(checkpoint_dir) or asset != asset_identity(urdf):
        raise ValueError("A checkpoint or asset changed during evaluation")

    for name, result in report["skills"].items():
        result["checkpoint"] = f"{name}.pt"
    report["inputs"] = inputs
    if reference_reports:
        report["comparisons"] = [compare_reports(previous, report, digest)
                                 for previous, digest in reference_reports]
    publish(output, report)
    return report


def print_comparisons(comparisons):
    for comparison in comparisons:
        print(f"Paired changes vs report {comparison['reference_report_sha256'][:12]} (current minus reference)")
        for row in comparison["table"]:
            before, after, delta = (row[key] for key in ("reference", "current", "delta"))
            before_error, after_error = (entry["tracking_error_mean_m"] for entry in (before, after))
            before_text = f"{before_error:.3f}" if before_error is not None else "missing"
            after_text = f"{after_error:.3f}" if after_error is not None else "missing"
            change = delta["tracking_error_mean_m"]
            tracking_delta = f"{change:+.3f} m" if change is not None else "unavailable"
            print(f"{row['skill']:8} {row['side']:5} | updates {before['updates']} -> {after['updates']} | "
                  f"tracking (m) {before_text} -> {after_text}, change {tracking_delta} | "
                  f"steps {before['tracking_step_denominator']}/{before['tracking_step_expected']} -> "
                  f"{after['tracking_step_denominator']}/{after['tracking_step_expected']} | "
                  f"complete {delta['completed_episodes']:+d} | recovered {delta['recovered_episodes']:+d} | "
                  f"motion {delta['motion_pass_episodes']:+d} | accepted {delta['accepted_episodes']:+d}")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, action="append", default=[],
                        help="Check pairing against an existing evaluation JSON (repeatable)")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        report = run(args.checkpoint_dir, args.output, references=args.reference,
                     urdf=args.urdf.expanduser().resolve(), workers=args.workers)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ET.ParseError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")

    for row in report["table"]:
        error = row["tracking_error_mean_m"]
        tracking = f"{error:.3f} m" if error is not None else "unmeasured"
        print(f"{row['skill']:8} {row['side']:5} | tracking {tracking} "
              f"({row['tracking_step_denominator']}/{row['tracking_step_expected']} steps) | "
              f"complete {row['completed_episodes']}/8 | motion {row['motion_pass_episodes']}/8 | "
              f"recovered {row['recovered_episodes']}/8 | failed {row['failed_episodes']} | "
              f"accepted {row['accepted_episodes']}/8")
    print(f"All three accepted: {report['all_three_randomized_accepted']}")
    attainment = report.get("bezier_attainment")
    if attainment:
        labels = {
            "step_hits": "steps", "interception_step_hits": "interception",
            "p4_step_hits": "P4", "all_steps_hits": f"all {attainment['skill_steps']} steps",
        }
        counts = []
        for name, label in labels.items():
            metric = attainment["overall"][name]
            if metric["status"] == "not_applicable":
                count = "n/a"
            else:
                hits = "?" if metric["hits"] is None else str(metric["hits"])
                count = f"{hits}/{metric['denominator']}"
            counts.append(f"{label} {count}")
        print(f"Bézier attainment ≤{attainment['tolerance_m']:.2f} m | {' | '.join(counts)}")
    print_comparisons(report.get("comparisons", ()))
    print(f"Evaluation saved to {args.output}")


if __name__ == "__main__":
    main()
