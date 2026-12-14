"""Prepare a new, writable grip_v2 run from an unpacked Shoumen snapshot."""
from argparse import ArgumentParser
from hashlib import sha256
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
    parent = ROOT / run["resume_from"]
    model = asset_identity(urdf)
    manifest = json.loads((source / "manifest.json").read_text())
    identity = saved_imitation_identity(manifest)
    verify_imitation_identity(run, identity, settings)
    if identity.get("imitation_mode") == KEEPER_V1:
        from shoumen.learning.keeper_motion import portable_reference

        portable_reference(ROOT, expected=identity["imitation_reference_sha256"])
    validate_milestone(parent, model)
    validate_milestone(source, model)
    history = manifest["reward_migration"]
    if (run["reward_profile"] != "grip_v2" or run["reward_migration"] != history
            or run["urdf_sha256"] != model["urdf_sha256"] or not manifest["all_skills_at_update"]):
        raise ValueError("Run settings and snapshot do not match")
    for filename, fingerprint in {"manifest.json": history["manifest_sha256"], **history["checkpoint_sha256"]}.items():
        if sha256((parent / filename).read_bytes()).hexdigest() != fingerprint:
            raise ValueError(f"Migration source differs for {filename}")
    run.update(urdf=str(urdf), resume_from=str(parent.resolve()))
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
    print(f"Restored grip_v2 update {manifest['updates']} into {output}")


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
