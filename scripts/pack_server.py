"""Build a portable Shoumen server archive and its SHA-256 checksums."""

from argparse import ArgumentParser
import gzip
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tarfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SOURCE_FILES = (
    ".gitignore", "AGENTS.md", "LICENSE", "MANIFEST.in", "README.md", "SERVER_REPRODUCTION.md",
    "THIRD_PARTY.md", "WORKSTATION_GUIDE.md", "pyproject.toml", ".agents/skills/LICENSE.mattpocock",
    ".scratch/workstation-handoff/map.md", ".scratch/workstation-handoff/spec.md",
)
HANDOFF_TICKETS = (
    ".scratch/workstation-handoff/issues/01-port.md",
    ".scratch/workstation-handoff/issues/02-low-level.md",
    ".scratch/workstation-handoff/issues/03-planner.md",
    ".scratch/reward-revision/map.md",
    ".scratch/reward-revision/spec.md",
    ".scratch/reward-revision/research.md",
    ".scratch/reward-revision/review.md",
    ".scratch/reward-revision/issues/01-low.md",
    ".scratch/reward-revision/issues/02-planner.md",
    ".scratch/reward-revision/issues/03-verify.md",
    ".scratch/reward-revision/issues/04-preview.md",
    ".scratch/reward-revision/issues/05-low-stability.md",
    ".scratch/vision-planner-10hz/issues/02-relative-memory.md",
    ".scratch/vision-planner-10hz/relative/collect.py",
    ".scratch/vision-planner-10hz/relative/compare.py",
    ".scratch/vision-planner-10hz/relative/catch_v2.patch",
)
SOURCE_TREES = ("src", "tests", "scripts", "docs", ".agents/skills")
SOURCE_TYPES = {".css", ".html", ".md", ".py", ".rst", ".sh", ".toml", ".yaml", ".yml"}
SOURCE_MARKERS = {".gitignore", ".gitkeep", "py.typed"}
GENERATED_DIRS = {"__pycache__", "build", "checkpoints", "dist", "logs", "outputs", "runs", "venv", "wandb"}
SKILLS = ("sidestep", "dive", "jump")
CHECKPOINT_DIR = "incoming/checkpoint"
KEEPER_PATH = "incoming/keeper_v1.npz"
GRIP_V1_MILESTONES = "runs/leg50_kd1/paper_newton_gpu4096_grip_v1/milestones"
CALIBRATION_PATH = "runs/calibration/head_camera.json"
EVALUATION_DIR = "incoming/evaluations"
EMPTY_GOAL_PATH = "incoming/fixtures/empty-goal.json"


def required_file(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected a regular file at {path}")
    return path


def read_json(path, label):
    try:
        return json.loads(path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON {label} at {path}: {exc}") from exc


def source_files(root, *, public=False):
    """Select portable files directly from the working tree."""
    root = root.resolve()
    files = {}
    # A clean Git checkout has neither workstation tickets nor a vendored skill tree.
    skills = root / ".agents/skills"
    with_skills = not public and (skills.exists() or skills.is_symlink())
    for name in (*SOURCE_FILES, *HANDOFF_TICKETS):
        if public and (name == "AGENTS.md" or name.startswith(".scratch/")):
            continue
        if not with_skills and name.startswith(".agents/"):
            continue
        path = root / name
        if name.startswith(".scratch/") and not path.exists() and not path.is_symlink():
            continue
        if path.resolve() != path:
            raise ValueError(f"Source path follows a symbolic link: {path}")
        files[name] = required_file(path)
    for tree in SOURCE_TREES:
        if not with_skills and tree == ".agents/skills":
            continue
        directory = root / tree
        if not directory.is_dir() or directory.resolve() != directory:
            raise ValueError(f"Expected a source directory without symbolic links at {directory}")
        for parent, directories, filenames in os.walk(directory):
            directories[:] = [
                name for name in directories
                if name not in GENERATED_DIRS and not name.startswith(".") and not name.endswith(".egg-info")
            ]
            for name in filenames:
                path = Path(parent) / name
                if (name not in SOURCE_MARKERS and path != root / "docs/video_motion.schema.json"
                        and (name.startswith(".") or path.suffix not in SOURCE_TYPES)):
                    continue
                if path.is_file() and not path.is_symlink():
                    files[path.relative_to(root).as_posix()] = path
    return files


def checkpoint_files(directory):
    manifest_path = required_file(directory / "manifest.json")
    manifest = read_json(manifest_path, "checkpoint manifest")
    skills = manifest.get("skills") if isinstance(manifest, dict) else None
    if not isinstance(skills, dict) or set(skills) != set(SKILLS) or any(
        not isinstance(entry, dict) or entry.get("checkpoint") != f"{name}.pt"
        for name, entry in skills.items()
    ):
        raise ValueError(f"Expected a frozen three-skill checkpoint manifest at {manifest_path}")
    names = ("manifest.json", *(f"{name}.pt" for name in SKILLS))
    return {f"{CHECKPOINT_DIR}/{name}": required_file(directory / name) for name in names}


def keeper_payload(root, manifest, *, with_keeper=False):
    """Package just the sampled poses, pinned to the checkpoint when present."""
    from shoumen.learning.imitation import KEEPER_V1, saved_imitation_identity
    from shoumen.learning.reward_profiles import FIFTY_HZ, saved_reward_identity

    expected = None
    if manifest.get("imitation_mode") == KEEPER_V1 or manifest.get("reward_profile") == FIFTY_HZ:
        if manifest.get("reward_profile") != FIFTY_HZ or manifest.get("imitation_mode") != KEEPER_V1:
            raise ValueError("50hz requires keeper_v1 with matching timing")
        saved_reward_identity(manifest)
        expected = saved_imitation_identity(manifest)["imitation_reference_sha256"]
    elif not with_keeper:
        return None
    # The default source-only CLI needs neither NumPy nor PyTorch.
    from shoumen.learning.keeper_motion import portable_reference

    return portable_reference(root, expected=expected)


def grip_milestone_files(directories):
    """Keep the frozen training parent and Planner trio separate from playback weights."""
    files = {}
    for directory in directories:
        group = checkpoint_files(directory)
        manifest = read_json(group[f"{CHECKPOINT_DIR}/manifest.json"], "grip_v1 milestone")
        update = manifest.get("updates")
        if (manifest.get("reward_profile") != "grip_v1" or manifest.get("imitation_mode") == "keeper_v1"
                or manifest.get("all_skills_at_update") is not True
                or type(update) is not int or update < 1
                or any(row.get("updates") != update for row in manifest["skills"].values())):
            raise ValueError(f"Expected one committed grip_v1 update at {directory}")
        prefix = f"{GRIP_V1_MILESTONES}/update_{update:07d}"
        if f"{prefix}/manifest.json" in files:
            raise ValueError(f"Duplicate grip_v1 update {update}")
        files.update({f"{prefix}/{path.name}": path for path in group.values()})
    return files


def evaluation_files(reports):
    files = {}
    basenames = set()
    for report in reports:
        path = required_file(report)
        if path.suffix != ".json":
            raise ValueError(f"Expected a .json reference report at {path}")
        basename = path.name.casefold()
        if basename in basenames:
            raise ValueError(f"Duplicate reference report basename: {path.name}")
        data = read_json(path, "reference report")
        skills = data.get("skills") if isinstance(data, dict) else None
        if not isinstance(skills, dict) or set(skills) != set(SKILLS) or any(
            not isinstance(entry, dict) or entry.get("status") != "evaluated" for entry in skills.values()
        ):
            raise ValueError(f"Expected a reference report with sidestep, dive and jump evaluated at {path}")
        basenames.add(basename)
        files[f"{EVALUATION_DIR}/{path.name}"] = path
    return files


def empty_goal_file(path):
    path = required_file(path)
    data = read_json(path, "empty-goal fixture")
    if not isinstance(data, dict):
        raise ValueError(f"Expected an empty-goal fixture at {path}")
    version = data.get("schema_version")
    count = data.get("count")
    on_target = data.get("on_target_count")
    shots = data.get("shots")
    if (type(version) is not int or version != 1 or type(count) is not int or count < 1
            or type(on_target) is not int or not 0 <= on_target <= count
            or not isinstance(shots, list) or len(shots) != count):
        raise ValueError(f"Expected a version 1 empty-goal fixture with matching shot counts at {path}")
    return path


def checksum_line(digest, name):
    escaped = name.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r")
    prefix = "\\" if escaped != name else ""
    return f"{prefix}{digest}  {escaped}\n"


def add_bytes(archive, name, contents, mode=0o644):
    member = tarfile.TarInfo(f"shoumen/{name}")
    # The Planner zips the extracted sources. A fixed 2000-01-01 UTC timestamp
    # keeps the tar reproducible and within ZIP's supported years in every zone.
    member.mtime = 946684800
    member.size = len(contents)
    member.mode = mode
    archive.addfile(member, BytesIO(contents))


def add_group(archive, files, checksum_path, *, checksum_root="."):
    checksums = []
    for name, path in sorted(files.items()):
        with path.open("rb") as source:
            contents = source.read()
            mode = stat.S_IMODE(os.fstat(source.fileno()).st_mode) & 0o777
        add_bytes(archive, name, contents, mode)
        relative = PurePosixPath(name).relative_to(checksum_root).as_posix()
        checksums.append(checksum_line(sha256(contents).hexdigest(), relative))
    add_bytes(archive, checksum_path, "".join(checksums).encode("utf-8"))


def pack(output, checkpoint=None, calibration=None, *, reference_reports=(), empty_goal=None, grip_milestones=(),
         with_keeper=False):
    sources = source_files(ROOT)
    checkpoints = checkpoint_files(checkpoint) if checkpoint is not None else None
    manifest = read_json(checkpoints[f"{CHECKPOINT_DIR}/manifest.json"], "checkpoint") if checkpoints else {}
    keeper = keeper_payload(ROOT, manifest, with_keeper=with_keeper)
    parents = grip_milestone_files(grip_milestones)
    calibration_file = required_file(calibration) if calibration is not None else None
    evaluations = evaluation_files(reference_reports)
    fixture = empty_goal_file(empty_goal) if empty_goal is not None else None
    if not output.name.endswith(".tar.gz"):
        raise ValueError("--output must name a .tar.gz archive")
    output.parent.mkdir(parents=True, exist_ok=True)
    checksum = output.with_name(f"{output.name}.sha256")
    with TemporaryDirectory(prefix=".pack-server-", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        staged_checksum = staged.with_name(checksum.name)
        with staged.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                add_group(archive, sources, "incoming/source.sha256")
                if checkpoints is not None:
                    add_group(archive, checkpoints, "incoming/checkpoints.sha256", checksum_root=CHECKPOINT_DIR)
                if keeper is not None:
                    add_bytes(archive, KEEPER_PATH, keeper)
                    line = checksum_line(sha256(keeper).hexdigest(), KEEPER_PATH)
                    add_bytes(archive, "incoming/keeper.sha256", line.encode())
                if parents:
                    add_group(archive, parents, "incoming/grip-v1.sha256")
                if calibration_file is not None:
                    add_group(archive, {CALIBRATION_PATH: calibration_file}, "incoming/calibration.sha256")
                if evaluations:
                    add_group(archive, evaluations, "incoming/evaluations.sha256")
                if fixture is not None:
                    add_group(archive, {EMPTY_GOAL_PATH: fixture}, "incoming/fixtures.sha256")
        with staged.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        staged_checksum.write_text(checksum_line(digest, output.name), encoding="utf-8")
        staged.replace(output)
        staged_checksum.replace(checksum)
    return checksum


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Frozen directory containing the manifest and three policies")
    parser.add_argument("--with-keeper", action="store_true",
                        help="Include the 50 Hz Keeper poses for training from scratch (automatic for 50hz checkpoints)")
    parser.add_argument("--grip-v1-milestone", type=Path, action="append", default=[],
                        help="Include a committed grip_v1 trio under its original update number (repeatable)")
    parser.add_argument("--calibration", type=Path, help="Optional head_camera.json to include")
    parser.add_argument("--reference-report", metavar="FILE", type=Path, action="append", default=[],
                        help="Optional three-skill evaluation JSON to include (repeatable)")
    parser.add_argument("--empty-goal", metavar="FILE", type=Path, help="Optional empty-goal replay fixture JSON to include")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/shoumen-server.tar.gz")
    args = parser.parse_args(argv)
    output = args.output.expanduser().absolute()
    try:
        checksum = pack(output, args.checkpoint and args.checkpoint.expanduser(),
                        args.calibration and args.calibration.expanduser(),
                        with_keeper=args.with_keeper,
                        grip_milestones=[path.expanduser() for path in args.grip_v1_milestone],
                        reference_reports=[path.expanduser() for path in args.reference_report],
                        empty_goal=args.empty_goal and args.empty_goal.expanduser())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(output)
    print(checksum)


if __name__ == "__main__":
    main()
