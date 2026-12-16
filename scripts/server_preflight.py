"""Check a server environment and the separately supplied Primebot T1 V2 assets."""

import argparse
import hashlib
from importlib import import_module, metadata
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = ROOT / ".cache/assets/primebot-t1-urdf/urdf/T1-V2.urdf"
URDF_SHA256 = "5f52126e4f6aa6eb67e3329b0bee8c2a645da3b96e98e3f59a574cc5e415f119"
# SHA-256 of sorted `<URDF-relative mesh path>\t<file SHA-256>\n` records.
MESH_SHA256 = "aa5a2785d9e651d2423136fc04c8e08a26783c847f92c04eb03dee7d380852ae"


def check_assets(urdf):
    urdf = urdf.expanduser().absolute()
    if not urdf.is_file():
        raise FileNotFoundError(f"T1 URDF missing or not a file at {urdf}. Set SHOUMEN_T1_URDF or supply --urdf.")
    urdf = urdf.resolve(strict=True)
    contents = urdf.read_bytes()
    actual = hashlib.sha256(contents).hexdigest()
    if actual != URDF_SHA256:
        raise ValueError(f"T1 URDF SHA-256 mismatch at {urdf} (got {actual})")

    meshes = sorted({mesh.attrib["filename"] for mesh in ET.fromstring(contents).findall(".//mesh")})
    digest = hashlib.sha256()
    for name in meshes:
        checksum = hashlib.sha256((urdf.parent / name).read_bytes()).hexdigest()
        digest.update(f"{name}\t{checksum}\n".encode())
    if digest.hexdigest() != MESH_SHA256:
        raise ValueError(f"T1 mesh contents differ from the verified upstream commit next to {urdf}")
    print(f"T1 V2 verified ({len(meshes)} meshes) at {urdf}", flush=True)
    return urdf


def check_runtime(evaluate):
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(f"Use Python 3.12; found {sys.version.split()[0]} at {sys.executable}")
    packages = {"isaaclab": "3.0.0", "newton": "1.6.1", "warp-lang": "1.17.0", "rsl-rl-lib": "5.5.1",
                "torch": "2.11.0"}
    if not evaluate:
        packages["isaacsim"] = "6.2.0.0"
    observed = {}
    for name, required in packages.items():
        installed = metadata.version(name)
        if installed.split("+")[0] != required:
            raise RuntimeError(f"Install {name} {required}; found {installed} at {sys.executable}")
        observed[name] = installed

    import shoumen

    print(f"Python {sys.version.split()[0]} at {sys.executable}", flush=True)
    print(" ".join(f"{name}={value}" for name, value in observed.items()), flush=True)
    print(f"Shoumen source at {shoumen.__file__}", flush=True)


def check_cuda(name):
    import torch
    import warp as wp

    device = torch.device(name)
    if device.type != "cuda" or torch.version.cuda != "13.0" or not torch.cuda.is_available():
        raise RuntimeError("Training requires a visible NVIDIA GPU and the PyTorch CUDA 13.0 wheel")
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        device = torch.device("cuda", index)
        torch.ones(1, device=device).add_(1).item()
        wp.get_device(str(device))
        info = torch.cuda.get_device_properties(device)
    print(f"{device} {info.name} ({info.total_memory / 2**30:.2f} GiB), CUDA {torch.version.cuda}", flush=True)
    return device


def smoke_native(device_name, urdf):
    from shoumen.kit_process import open_native_kit

    # Keep the preflight arguments out of Kit's argument parser.
    sys.argv[:] = sys.argv[:1]
    with open_native_kit(device_name, True, physics="newton"):
        import torch

        from shoumen.learning.motion import SIDESTEP
        from shoumen.tasks.goalkeeper_direct.config.t1.native_train_env import open_native_newton_task
        from shoumen.learning.front_pair import GAP_OBS_DIM
        from shoumen.timing import CONTROL_HZ, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL

        device = check_cuda(device_name)
        with open_native_newton_task(1, skills=(SIDESTEP,), seed=42, randomize=False,
                                     urdf=urdf, device=str(device)) as env, torch.inference_mode():
            env.reset()
            action = torch.zeros(env.action_space.shape, device=device)
            observation, reward, _, _, info = env.step(action)
            if (env.physics_dt != 1 / PHYSICS_HZ or env.step_dt != 1 / CONTROL_HZ
                    or not info["physics_steps"].eq(PHYSICS_STEPS_PER_CONTROL).all()):
                raise RuntimeError("Native Newton clock differs from the 500/50 Hz training profile")
            policy = observation["policy"]
            if policy.shape != (1, GAP_OBS_DIM) or policy.device != device:
                raise RuntimeError(f"Unexpected native Newton observation {tuple(policy.shape)} on {policy.device}")
            if not torch.isfinite(policy).all() or not torch.isfinite(reward).all():
                raise RuntimeError("Native Newton returned a non-finite observation or reward")
            print(f"Native Newton CUDA headless reset and step passed, policy shape {tuple(policy.shape)}",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--assets-only", action="store_true", help="Check asset files without simulation packages")
    profile.add_argument("--evaluate", action="store_true", help="Check the independent CPU evaluation runtime")
    parser.add_argument("--urdf", type=Path, default=os.environ.get("SHOUMEN_T1_URDF") or DEFAULT_URDF)
    parser.add_argument("--device", default="cuda:0", help="CUDA device for the default training profile")
    parser.add_argument("--smoke", action="store_true", help="Step the selected physics runtime without training")
    args = parser.parse_args()
    if args.assets_only and args.smoke:
        parser.error("--smoke requires a simulation runtime")

    try:
        urdf = check_assets(args.urdf)
        if args.assets_only:
            return
        check_runtime(args.evaluate)
        if args.evaluate:
            import_module("shoumen.evaluate_skills")
            if args.smoke:
                subprocess.run([sys.executable, str(ROOT / "tests/check_t1.py"), "--urdf", str(urdf)],
                               check=True)
        elif args.smoke:
            smoke_native(args.device, urdf)
        else:
            check_cuda(args.device)
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Preflight failed: {exc}\n")

    print("Server preflight passed", flush=True)


if __name__ == "__main__":
    main()
