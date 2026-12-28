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


def add_trio(files, directory, *, frozen=False):
    """Check policy identity and clocks before relocating a 50 Hz trio."""
    from shoumen.learning.imitation import KEEPER_V1, saved_imitation_identity, verify_imitation_identity
    from shoumen.learning.reward_profiles import FIFTY_HZ, reward_identity, verify_reward_identity

    group = server.checkpoint_files(directory)
    manifest = server.read_json(directory / "manifest.json", "trio")
    identity = saved_imitation_identity(manifest)
    if identity.get("imitation_mode") != KEEPER_V1:
        raise ValueError("50hz snapshots require the Keeper prior")
    reward = reward_identity(FIFTY_HZ, curve_parent_sha256=manifest.get("curve_parent_sha256"))
    verify_reward_identity(manifest, reward, directory / "manifest.json")
    u = manifest["updates"]
    if not manifest["all_skills_at_update"]:
        raise ValueError(f"Expected a single 50hz update at {directory}")
    prefix = "incoming/planner/frozen" if frozen else server.CHECKPOINT_DIR
    if f"{prefix}/manifest.json" in files:
        raise ValueError("Duplicate skill group")
    for skill, name in enumerate(server.SKILLS, 1):
        payload = read_pt(group[f"{server.CHECKPOINT_DIR}/{name}.pt"])
        meta = payload["infos"]
        verify_imitation_identity(meta, identity, directory / f"{name}.pt")
        verify_reward_identity(meta, reward, directory / f"{name}.pt")
        if (meta["skill_id"] != skill or meta["updates"] != u or meta["obs_dim"] != 438
                or any(meta[k] != manifest["skills"][name][k] for k in ("seed", "sample_steps", "updates"))):
            raise ValueError(f"Inconsistent {name} snapshot")
        meta["urdf"] = ASSET
        files[f"{prefix}/{name}.pt"] = pt_bytes(payload)
    files[f"{prefix}/manifest.json"] = encode(manifest)
    return prefix


def add_low_snapshot(files, low):
    """A 50 Hz run has no migration parent and does not need a Planner."""
    from shoumen.learning.imitation import saved_imitation_identity, verify_imitation_identity
    from shoumen.learning.reward_profiles import saved_reward_identity, verify_reward_identity

    manifest = server.read_json(server.required_file(low / "manifest.json"), "trio")
    settings = low.parent.parent / "run.json"
    run = server.read_json(server.required_file(settings), "low-level training settings")
    verify_imitation_identity(run, saved_imitation_identity(manifest), settings)
    verify_reward_identity(run, saved_reward_identity(manifest), settings)
    add_trio(files, low)
    files[server.KEEPER_PATH] = server.keeper_payload(ROOT, manifest)
    run.update(urdf=ASSET, resume_from=None, source=None)
    files["incoming/low_run.json"] = encode(run)
    return manifest


def add_snapshot(files, low, frozen, parent, planner, calibration):
    """Check original links first. Rebind hashes only after relocating the exact same tensors."""
    from shoumen.learning.imitation import saved_imitation_identity, verify_imitation_identity

    if parent is not None:
        raise ValueError("Do not supply a migration parent for a 50hz snapshot")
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
    manifest = add_low_snapshot(files, low)
    for name in server.SKILLS:
        if digest(server.required_file(frozen / f"{name}.pt").read_bytes()) != ident["low_level_sha256"][name]:
            raise ValueError(f"Planner low-level dependency differs: {name}")
    fdir = server.CHECKPOINT_DIR
    if not frozen.samefile(low):
        other = server.read_json(frozen / "manifest.json", "frozen trio")
        verify_imitation_identity(other, saved_imitation_identity(manifest), frozen / "manifest.json")
        fdir = add_trio(files, frozen, frozen=True)
    high["low_level_directory"] = fdir
    ident["low_level_sha256"] = {n: digest(files[f"{fdir}/{n}.pt"]) for n in server.SKILLS}
    files[PLANNER] = pt_bytes(high)
    return manifest["updates"], high["updates"]


def pack(output, *, low=None, frozen=None, parent=None, planner=None, calibration=None, evaluation=None):
    if output.suffix != ".zip":
        raise ValueError("Expected a .zip filename")
    files = sources(ROOT)
    if any((low, frozen, parent, planner, calibration, evaluation)):
        if not low or parent or (any((frozen, planner, calibration)) and not all((frozen, planner, calibration))):
            raise ValueError("Provide --low alone or with --frozen, --planner and --calibration. No parent is used.")
        if planner:
            u, high = add_snapshot(files, low, frozen, parent, planner, calibration)
            print(f"50 Hz low-level update {u}, planner update {high}")
        else:
            u = add_low_snapshot(files, low)["updates"]
            print(f"50 Hz low-level update {u}")
        if evaluation:
            cfg = server.read_json(evaluation / "config.json", "evaluation")
            if cfg["update"] != u or any(digest((low / k).read_bytes()) != cfg["weights"][k]
                                         for k in ("manifest.json", "sidestep.pt", "dive.pt", "jump.pt")):
                raise ValueError("Evaluation is for a different low-level checkpoint")
            files[f"results/{u}/index.html"] = server.required_file(evaluation / "index.html").read_bytes()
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
    for flag in ("low", "frozen", "planner", "calibration", "evaluation"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    pack(**vars(parser.parse_args()))
