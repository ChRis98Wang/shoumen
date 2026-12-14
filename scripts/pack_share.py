"""Export a shareable Shoumen ZIP, optionally including a matched T1 training snapshot."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

if __package__:
    from . import pack_server as server
else:
    import pack_server as server


ROOT = Path(__file__).resolve().parents[1]
ASSET = ".cache/assets/primebot-t1-urdf/urdf/T1-V2.urdf"
PLANNER = "incoming/planner/latest.pt"


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def write_zip(target, files):
    """Write one tree with detached and in-archive checksums. No filesystem metadata."""
    sums = []
    with ZipFile(target, "w") as z:
        def add(name, data):
            if Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name or "\n" in name:
                raise ValueError(f"Invalid export path: {name}")
            info = ZipInfo("shoumen/" + name, (2000, 1, 1, 0, 0, 0))
            info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=5)

        for name, data in sorted(files.items()):
            if name == "incoming/SHA256SUMS":
                raise ValueError("Reserved checksum path")
            add(name, data)
            sums.append(server.checksum_line(digest(data), name))
        add("incoming/SHA256SUMS", "".join(sums).encode())


def sources(root):
    public = server.source_files(root, public=True)
    public["SHARE.md"] = server.required_file(root / "SHARE.md")
    files = {}
    for name, path in public.items():
        data = path.read_bytes()
        if name.endswith((".md", ".html")):
            # Turn workstation examples into commands run from the unpacked project.
            data = re.sub(rb"cd /home/[^/\s]+/shoumen\b", b"# Run from the shoumen directory", data)
            data = re.sub(rb"/home/[^/\s]+/tgi_q1/\.venv/bin/", b".runtime/isaaclab-3.0-kit/bin/", data)
        files[name] = data
    for file in ("collect.py", "compare.py", "catch_v2.patch"):
        name = "examples/relative/" + file
        src = root / ".scratch/vision-planner-10hz/relative" / file
        if not src.exists():
            src = root / name
        if src.exists():
            files[name] = server.required_file(src).read_bytes()
    files["docs/EGO_DEPTH.md"] = files["docs/EGO_DEPTH.md"].replace(
        b".scratch/vision-planner-10hz/relative", b"examples/relative")
    if b"## " in files["WORKSTATION_GUIDE.md"]:
        # Private tracker links from the internal handoff are not part of a public ZIP.
        guide = files["WORKSTATION_GUIDE.md"].decode()
        if "## 第一次在新机" in guide:
            notes = guide[guide.index("## 第一次在新机"):]
            notes = "\n".join(line for line in notes.splitlines() if ".scratch/" not in line)
            files["WORKSTATION_GUIDE.md"] = (
                "# 工作站迁移\n\n本包请先读 [开箱说明](SHARE.md) 和 [服务器安装步骤](SERVER_REPRODUCTION.md)。"
                "下方保留旧实验使用的迁移方法，权重路径以开箱说明为准。\n\n" + notes + "\n"
            ).encode()
    if b"(SHARE.md)" not in files["README.md"]:
        files["README.md"] = files["README.md"].replace(
            b"\n", "\n\n**[分享包开箱说明 · 安装、回放和续训](SHARE.md)**\n".encode(), 1)
    files["incoming/source.sha256"] = "".join(
        server.checksum_line(digest(data), name) for name, data in sorted(files.items())
    ).encode()
    return files


def pt_bytes(payload):
    import torch
    buf = BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def read_pt(path):
    import torch
    return torch.load(server.required_file(path), map_location="cpu", weights_only=True)


def add_trio(files, directory, profile, migration=None):
    from shoumen.learning.imitation import KEEPER_V1, saved_imitation_identity, verify_imitation_identity

    group = server.checkpoint_files(directory)
    manifest = server.read_json(directory / "manifest.json", "trio")
    identity = saved_imitation_identity(manifest)
    if identity.get("imitation_mode") == KEEPER_V1 and profile != "grip_v2":
        raise ValueError("keeper_v1 requires a grip_v2 checkpoint")
    u = manifest["updates"]
    if manifest["reward_profile"] != profile or not manifest["all_skills_at_update"]:
        raise ValueError(f"Expected a single {profile} update at {directory}")
    prefix = server.CHECKPOINT_DIR if migration else f"{server.GRIP_V1_MILESTONES}/update_{u:07d}"
    if f"{prefix}/manifest.json" in files:
        raise ValueError("Duplicate skill group")
    for name in server.SKILLS:
        payload = read_pt(group[f"{server.CHECKPOINT_DIR}/{name}.pt"])
        meta = payload["infos"]
        verify_imitation_identity(meta, identity, directory / f"{name}.pt")
        if (meta["reward_profile"] != profile or meta["updates"] != u or meta["obs_dim"] != 438
                or any(meta[k] != manifest["skills"][name][k] for k in ("seed", "sample_steps", "updates"))):
            raise ValueError(f"Inconsistent {name} snapshot")
        meta["urdf"] = ASSET
        if migration:
            if meta["reward_migration"] != manifest["reward_migration"]:
                raise ValueError("Mixed migration sources")
            meta["reward_migration"] = migration
            meta["origin"]["checkpoint"] = f"{migration['source']}/{name}.pt"
            if meta.get("last_metric") is not None:
                meta["last_metric"]["reward_migration"] = migration
        files[f"{prefix}/{name}.pt"] = pt_bytes(payload)
    if migration:
        manifest["reward_migration"] = migration
    files[f"{prefix}/manifest.json"] = encode(manifest)
    return prefix


def add_snapshot(files, low, frozen, parent, planner, calibration):
    """Check original links first. Rebind hashes only after relocating the exact same tensors."""
    from shoumen.learning.imitation import saved_imitation_identity, verify_imitation_identity

    high = read_pt(planner)
    ident = high["identity"]
    if (high["format"] != "shoumen-planner-ppo-v1" or ident["vision_mode"] != "relative-depth"
            or ident.get("planner_reward") != "catch_v2" or ident.get("legacy_baseline") is not False):
        raise ValueError("Expected a relative-depth catch_v2 PPO checkpoint")
    predictor = server.required_file(planner.with_name("predictor.pt")).read_bytes()
    if digest(predictor) != ident.get("predictor_sha256"):
        raise ValueError("Planner predictor differs")
    files["incoming/planner/predictor.pt"] = predictor
    camera = server.required_file(calibration).read_bytes()
    if ident["calibration_sha256"] != digest(camera):
        raise ValueError("Planner calibration differs")
    files[server.CALIBRATION_PATH] = camera
    old = server.read_json(low / "manifest.json", "trio")
    settings = low.parent.parent / "run.json"
    run = server.read_json(settings, "low-level training settings")
    verify_imitation_identity(run, saved_imitation_identity(old), settings)
    keeper = server.keeper_payload(ROOT, old)
    if keeper is not None:
        files[server.KEEPER_PATH] = keeper
    original = old["reward_migration"]
    for name in server.SKILLS:
        file = name + ".pt"
        if digest(server.required_file(frozen / file).read_bytes()) != ident["low_level_sha256"][name]:
            raise ValueError(f"Planner low-level dependency differs: {name}")
        if digest(server.required_file(parent / file).read_bytes()) != original["checkpoint_sha256"][file]:
            raise ValueError(f"Migration parent differs: {name}")
    if digest(server.required_file(parent / "manifest.json").read_bytes()) != original["manifest_sha256"]:
        raise ValueError("Migration manifest differs")
    pdir = add_trio(files, parent, "grip_v1")
    migration = dict(original, source=pdir, manifest_sha256=digest(files[pdir + "/manifest.json"]),
                     checkpoint_sha256={n+".pt": digest(files[f"{pdir}/{n}.pt"]) for n in server.SKILLS})
    low_dir = add_trio(files, low, "grip_v2", migration)
    # A Planner frozen on the very same trio must use its relocated PT hashes.
    # Do not substitute an arbitrary new low-level milestone for a frozen one.
    fdir = low_dir if frozen.samefile(low) else add_trio(files, frozen, "grip_v1")
    if run.get("reward_migration") != original or run["reward_profile_sha256"] != old["reward_profile_sha256"]:
        raise ValueError("Run configuration is not the source of this snapshot")
    run.update(urdf=ASSET, resume_from=pdir, reward_migration=migration)
    files["incoming/low_run.json"] = encode(run)
    high["low_level_directory"] = fdir
    ident["low_level_sha256"] = {n: digest(files[f"{fdir}/{n}.pt"]) for n in server.SKILLS}
    files[PLANNER] = pt_bytes(high)
    return old["updates"], high["updates"]


def pack(output, *, low=None, frozen=None, parent=None, planner=None, calibration=None, evaluation=None):
    if output.suffix != ".zip":
        raise ValueError("Expected a .zip filename")
    files = sources(ROOT)
    if any((low, frozen, parent, planner, calibration, evaluation)):
        if not all((low, frozen, parent, planner, calibration)):
            raise ValueError("Provide all model groups and calibration, or none for a source-only ZIP")
        u, high = add_snapshot(files, low, frozen, parent, planner, calibration)
        if evaluation:
            cfg = server.read_json(evaluation / "config.json", "evaluation")
            if cfg["update"] != u or any(digest((low / k).read_bytes()) != cfg["weights"][k]
                                         for k in ("manifest.json", "sidestep.pt", "dive.pt", "jump.pt")):
                raise ValueError("Evaluation is for a different low-level checkpoint")
            files[f"results/{u}/index.html"] = server.required_file(evaluation / "index.html").read_bytes()
        print(f"Low-level update {u}, planner update {high}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        write_zip(staged, files)
        checksum = staged.with_name(output.name + ".sha256")
        checksum.write_text(server.checksum_line(digest(staged.read_bytes()), output.name))
        staged.replace(output)
        checksum.replace(output.with_name(checksum.name))
    print(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for flag in ("low", "frozen", "parent", "planner", "calibration", "evaluation"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    pack(**vars(parser.parse_args()))
