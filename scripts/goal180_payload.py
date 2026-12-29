"""Continue a pinned goal180 Keeper trio under 0–3 kg payloads in a separate run."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
FILES = ("manifest.json", "sidestep.pt", "dive.pt", "jump.pt")


def training_command(report, total=None, output=None):
    report = report.expanduser()
    if report.is_dir():
        report = report / "report.json"
    config = json.loads(report.read_text())["config"]
    source = Path(config["checkpoint_dir"]).resolve(strict=True)
    hashes = {name: sha256((source / name).read_bytes()).hexdigest() for name in FILES}
    if hashes != config["weights"]:
        raise ValueError("The milestone changed after evaluation. Supply the original evaluated files.")
    manifest = json.loads((source / "manifest.json").read_text())
    step = manifest["updates"]
    if (manifest.get("curve_profile") != "goal180" or config.get("evaluation_curve_profile") != "goal180"
            or step != config["update"] or not manifest["all_skills_at_update"]):
        raise ValueError("Expected an evaluated, synchronized goal180 training milestone.")
    total = step + 2 if total is None else total
    if total <= step:
        raise ValueError(f"--total-updates must exceed the parent update {step}")
    run = source.parent.parent if source.parent.name == "milestones" else source
    output = (output or ROOT / "runs" / f"goal180-3kg-u{step}-{hashes['manifest.json'][:10]}").expanduser().resolve()
    if output == run or run in output.parents or output in run.parents:
        raise ValueError("Choose an output separate from the parent run.")
    saved = output / "run.json"
    if saved.exists():
        settings = json.loads(saved.read_text())
        if (settings.get("resume_from") != str(source) or settings.get("curve_profile") != "goal180"
                or settings.get("tracker_dr") != {"preset": "deploy-wide-3kg", "disable": []}):
            raise ValueError("Output belongs to another run. Choose a different --output.")
    else:
        prior = run / "run.json"
        settings = json.loads(prior.read_text()) if prior.exists() else {}
    return ["bash", "scripts/train_50hz.sh", "--resume-from", str(source), "--output", str(output),
            "--skill", "all", "--headless", "--dr-preset", "deploy-wide-3kg",
            "--urdf", config["urdf"], "--num-envs", str(settings.get("num_envs", 4096)),
            "--horizon", str(settings.get("horizon", 40)), "--milestone-every", str(settings.get("milestone_every", 250)),
            "--total-updates", str(total)]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Completed native eval directory or report.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--total-updates", type=int, help="Cumulative updates per skill. Default runs two more.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    command = training_command(args.report, args.total_updates, args.output)
    env = dict(os.environ, SHOUMEN_KEEPER_CURVE="goal180", SHOUMEN_T1_URDF=command[command.index("--urdf") + 1])
    print("SHOUMEN_KEEPER_CURVE=goal180", shlex.join(command), flush=True)
    if args.dry_run:
        return
    subprocess.run(["bash", "scripts/train_50hz.sh", "--check"], cwd=ROOT, env=env, check=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    out = Path(command[command.index("--output") + 1])
    dr = json.loads((out / "dr_resolved.yaml").read_text())
    payload = dr["domains"]["payload"]
    samples = dr["evidence"]["reset_readback"]["payload_kg"]
    if (not payload["enabled"] or payload["baseline"] != [0., 3.] or not samples
            or not all(0 <= kg <= 3 for kg in samples)):
        raise RuntimeError("Unexpected payload readback. Inspect dr_resolved.yaml before continuing.")
    print(f"BASELINK payload 0–3 kg, first reset samples {samples} kg | {out}")


if __name__ == "__main__":
    main()
