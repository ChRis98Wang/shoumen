"""Prepare a new, writable 50 Hz run from an unpacked Shoumen snapshot."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def restore(output, urdf):
    from shoumen.learning.imitation import KEEPER_V1, saved_imitation_identity, verify_imitation_identity
    from shoumen.learning.reward_profiles import FIFTY_HZ, reward_identity, verify_reward_identity

    if __package__:
        from .evaluate_milestone import asset_identity, validate_milestone
    else:
        from evaluate_milestone import asset_identity, validate_milestone

    source = ROOT / "incoming/checkpoint"
    settings = ROOT / "incoming/low_run.json"
    if not settings.is_file():
        raise ValueError("Use the full ZIP with incoming/low_run.json")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new training directory: {output}")
    run = json.loads(settings.read_text())
    model = asset_identity(urdf)
    manifest = json.loads((source / "manifest.json").read_text())
    identity = saved_imitation_identity(manifest)
    verify_imitation_identity(run, identity, settings)
    if identity.get("imitation_mode") != KEEPER_V1:
        raise ValueError("Expected 50 Hz Keeper training settings")
    from shoumen.learning.keeper_motion import portable_reference

    portable_reference(ROOT, expected=identity["imitation_reference_sha256"])
    reward = reward_identity(FIFTY_HZ, curve_parent_sha256=manifest.get("curve_parent_sha256"))
    verify_reward_identity(manifest, reward, source / "manifest.json")
    verify_reward_identity(run, reward, settings)
    validate_milestone(source, model)
    if (run.get("resume_from") or run.get("source") or run["urdf_sha256"] != model["urdf_sha256"]
            or not manifest["all_skills_at_update"]):
        raise ValueError("Run settings and 50 Hz snapshot do not match")
    run.update(urdf=str(urdf))
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "new"
        milestone = work / "milestones" / f"update_{manifest['updates']:07d}"
        milestone.mkdir(parents=True)
        shutil.copyfile(source / "manifest.json", milestone / "manifest.json")
        for name in ("sidestep", "dive", "jump"):
            filename = name + ".pt"
            shutil.copyfile(source / filename, milestone / filename)
            os.link(milestone / filename, work / filename)
        (work / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        (work / "progress.json").write_text(json.dumps(manifest, indent=2) + "\n")
        work.rename(output)
    print(f"Restored 50 Hz update {manifest['updates']} into {output}")


if __name__ == "__main__":
    from shoumen.assets.asset import DEFAULT_URDF

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    args = parser.parse_args()
    try:
        restore(args.out_dir.expanduser().absolute(), args.urdf.expanduser().resolve())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
