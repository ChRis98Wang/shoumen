"""Open the registered T1 articulation and the official Isaac Lab environment window."""

import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _select_joint(env, name, gui):
    import omni.usd
    from pxr import Usd, UsdPhysics

    robot = env.scene.articulations["robot"]
    root = env.sim.stage.GetPrimAtPath("/World/envs/env_0/Robot")
    joints = {p.GetName(): p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)}
    if name not in joints:
        raise ValueError(f"Unknown joint {name!r}. Available joints: {', '.join(sorted(joints))}")
    joint = joints[name]
    if gui:
        omni.usd.get_context().get_selection().set_selected_prim_paths([str(joint.GetPath())], True)
    drive = UsdPhysics.DriveAPI.Get(joint, "angular")
    window = getattr(env, "_window", None)
    title = window.ui_window.title if window is not None else None
    if gui and (title != "IsaacLab" or not window.ui_window.visible):
        raise RuntimeError("Isaac Lab did not open its environment window")
    print(json.dumps(dict(event="t1_articulation", window=title, device=str(env.device),
                          robot=str(root.GetPath()), num_dofs=robot.num_joints, usd_joints=len(joints),
                          selected=str(joint.GetPath()), angular_drive=bool(drive))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--joint", default="FL_KNEE_Joint", help="Joint initially selected in Stage")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, default=0, help="Exit after N steps (default: interactive)")
    parser.add_argument("--stream", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--control", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--crowd-stage", type=Path, help=argparse.SUPPRESS)
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--follow", type=int)
    camera.add_argument("--overview", action="store_true")
    args = parser.parse_args()
    if args.steps < 0 or args.headless and not args.steps:
        parser.error("--headless needs a positive --steps limit")
    if any((args.stream, args.control, args.crowd_stage)) and not all((args.stream, args.control, args.crowd_stage)):
        parser.error("The live viewer requires --stream, --control and --crowd-stage together")
    if find_spec("isaacsim") is None:
        from shoumen.kit_process import _kit_environment, native_lab_python
        kit = Path(os.environ.get("SHOUMEN_ISAACSIM_PYTHON", native_lab_python(ROOT))).absolute()
        if not kit.is_file() or kit == Path(sys.executable):
            parser.error("Set SHOUMEN_ISAACSIM_PYTHON to an Isaac Lab Python with Isaac Sim installed")
        os.execve(str(kit), [str(kit), "-u", str(Path(__file__).resolve()), *sys.argv[1:]], _kit_environment())
    sys.argv = sys.argv[:1]

    from shoumen.kit_process import open_native_kit
    with open_native_kit(args.device, args.headless) as app:
        import gymnasium as gym
        import torch
        import shoumen.tasks
        from shoumen.tasks.goalkeeper_direct.config.t1 import INSPECT_TASK_ID
        from isaaclab_tasks.utils import parse_env_cfg

        if not args.device.startswith("cuda") or not torch.cuda.is_available():
            parser.error("The T1 inspection environment requires an available CUDA device")
        cfg = parse_env_cfg(INSPECT_TASK_ID, device=args.device, num_envs=1, use_fabric=False)
        if args.urdf:
            cfg.urdf = str(args.urdf.expanduser().resolve(strict=True))
        if args.crowd_stage:
            cfg.crowd_stage = str(args.crowd_stage.resolve(strict=True))
        env = gym.make(INSPECT_TASK_ID, cfg=cfg)
        try:
            env.reset()
            _select_joint(env.unwrapped, args.joint, not args.headless)
            if args.stream is not None:
                from shoumen.lab_live_view import run_live

                run_live(env, app, stream=args.stream, control=args.control, crowd_stage=args.crowd_stage,
                         follow=args.follow, overview=args.overview, smoke_steps=args.steps)
            else:
                steps = 0
                action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
                with torch.inference_mode():
                    while app.is_running() and (not args.steps or steps < args.steps):
                        env.step(action)
                        steps += 1
                if args.steps and steps != args.steps:
                    raise RuntimeError(f"Isaac Sim exited after {steps} of {args.steps} steps")
                print(json.dumps(dict(event="t1_inspect_closed", steps=steps)), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
