"""Present live policy poses in the native Isaac Sim viewport and timeline."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from traceback import print_exc

import numpy as np

if not __package__:
    # The single-skill viewer starts in a separate Kit Python environment.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


T1 = "/World/T1"
BASE = f"{T1}/BASELINK"
MOUNT = f"{BASE}/CameraMount"
CAMERAS = {"overview": "/World/Overview", "head": f"{MOUNT}/HeadCamera"}
TRANSLATE = "xformOp:translate"
ORIENT = "xformOp:orient"
ROTATE = "xformOp:rotateXYZ"
MOUNT_FIELDS = ("translation_m", "rotation_xyz_deg")


def _atomic_text(path, content, *, create_parent=True):
    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            pending = Path(output.name)
            output.write(content)
        os.replace(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def _log(event, **data):
    print(json.dumps({"event": event, **data}, allow_nan=False), flush=True)


class MountCalibration:
    def __init__(self, prim, path):
        from pxr import Gf

        self.path = path
        self._translate = prim.GetAttribute(TRANSLATE)
        self._rotate = prim.GetAttribute(ROTATE)
        self._vector_types = (Gf.Vec3d, Gf.Vec3f)
        self.default = self.read()
        self.loaded = self.path.exists()
        if self.loaded:
            self.apply(json.loads(self.path.read_text(encoding="utf-8")))

    def read(self):
        values = (self._translate.Get(), self._rotate.Get())
        if any(value is None for value in values):
            raise ValueError(f"{MOUNT} requires authored {TRANSLATE} and {ROTATE} values")
        return dict(zip(MOUNT_FIELDS, (list(value) for value in values), strict=True))

    def apply(self, values):
        vectors = [np.asarray(values[field], dtype=float) for field in MOUNT_FIELDS]
        if any(vector.shape != (3,) or not np.isfinite(vector).all() for vector in vectors):
            raise ValueError("Camera calibration translation and rotation must be finite XYZ triples")
        for attribute, vector_type, vector in zip(
            (self._translate, self._rotate), self._vector_types, vectors, strict=True,
        ):
            if not attribute.Set(vector_type(*vector)):
                raise RuntimeError(f"Could not set {attribute.GetPath()}")

    def save(self, path=None):
        _atomic_text(path or self.path, json.dumps(self.read(), indent=2, allow_nan=False) + "\n")


class PoseStream:
    def __init__(self, stage, path, *, crowd=False):
        self.stage = stage
        self.path = path
        self.crowd = crowd
        self._file_token = None
        self._link_names = None
        self._translate = ()
        self._orient = ()
        self._lane_trace = None
        self._crowd_poses = None
        self.index = -1

    def read(self):
        from pxr import Gf

        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        token = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if token == self._file_token:
            return None
        with np.load(self.path, allow_pickle=False) as data:
            frame = data["frame"].item()
            if not isinstance(frame, int) or frame < 0:
                raise ValueError("Snapshot frame must be a nonnegative integer")
            self._file_token = token
            if frame <= self.index:
                return None
            pose = data["poses"]
            raw_names = data["names"]
            if self.crowd and pose.ndim == 2:
                pose = pose[None]
            shape_matches = (
                pose.ndim == 3 and pose.shape[0] > 0 and pose.shape[1:] == (raw_names.size, 7)
                if self.crowd else pose.shape == (raw_names.size, 7)
            )
            if (raw_names.ndim != 1 or raw_names.dtype.kind != "U" or raw_names.size == 0
                    or not shape_matches or pose.dtype.kind != "f" or not np.isfinite(pose).all()):
                raise ValueError("Snapshot requires finite link poses and matching Unicode link names")
            names = tuple(raw_names.tolist())
            status = {key: data[key].item() for key in ("skill", "stage", "side", "checkpoint_steps")}
            if "trace" in data and not self.crowd:
                from shoumen.play_traces import LaneTrace, TraceFrame
                if self._lane_trace is None:
                    self._lane_trace = LaneTrace(self.stage, "/World/T1SinglePlayGuides")
                status["trace_label"] = self._lane_trace.update(TraceFrame.unpack(data["trace"]))
            elif self._lane_trace is not None:
                self._lane_trace.clear()
            for key in ("update", "control_frame"):
                if key in data:
                    status[key] = data[key].item()
            valid = np.atleast_1d(data["valid"]) if self.crowd and "valid" in data else None
        if not np.allclose(np.linalg.norm(pose[..., 3:], axis=-1), 1.0, atol=1e-4):
            raise ValueError(f"Snapshot {frame} contains a non-unit link orientation")
        if self._link_names is None:
            if self.crowd:
                self._bind_crowd(pose.shape[0], names)
            else:
                self._bind(names)
        if names != self._link_names:
            raise ValueError("Body names changed within one stream")
        if self.crowd:
            started = monotonic()
            self._crowd_poses.apply(pose, valid)
            self._crowd_latest = (pose, valid)
            status["usd_update_ms"] = (monotonic() - started) * 1000
            status["world_count"] = pose.shape[0]
            status["instance_count"] = pose.shape[0] * len(names)
            status["visible_world_count"] = int(valid.sum()) if valid is not None else pose.shape[0]
        else:
            for translation, orientation, (x, y, z, qx, qy, qz, qw) in zip(
                self._translate, self._orient, pose.tolist(), strict=True,
            ):
                translation.Set(Gf.Vec3d(x, y, z))
                orientation.Set(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
        self.index = frame
        base_link = pose[0] if self.crowd else pose
        return {"frame": frame, "body_count": len(names),
                "base_pose_world_xyzw": base_link[names.index("BASELINK")].tolist(), **status}

    def _bind_crowd(self, count, names):
        if __package__:
            from .crowd_view import CrowdPoses
        else:
            from crowd_view import CrowdPoses

        self._crowd_poses = CrowdPoses(self.stage, count, names)
        self._link_names = names

    def _bind(self, names):
        from pxr import Sdf

        if "BASELINK" not in names or len(set(names)) != len(names):
            raise ValueError("Snapshot link names must be unique and include BASELINK")
        prims = [self.stage.GetPrimAtPath(f"{T1}/{name}") for name in names]
        if not all(prims):
            raise ValueError("At least one snapshot link is missing from the Isaac Sim stage")
        translate = tuple(prim.GetAttribute(TRANSLATE) for prim in prims)
        orient = tuple(prim.GetAttribute(ORIENT) for prim in prims)
        if (not all(attr and attr.GetTypeName() == Sdf.ValueTypeNames.Double3 for attr in translate)
                or not all(attr and attr.GetTypeName() == Sdf.ValueTypeNames.Quatd for attr in orient)):
            raise ValueError("Snapshot link transforms require double3 translations and quatd orientations")
        self._link_names, self._translate, self._orient = names, translate, orient

    def check_base_pose(self, expected):
        if self.crowd:
            self._crowd_poses.check_sample(*self._crowd_latest)
            return
        index = self._link_names.index("BASELINK")
        orientation = self._orient[index].Get()
        observed = (*self._translate[index].Get(), *orientation.GetImaginary(), orientation.GetReal())
        np.testing.assert_allclose(observed, expected, atol=1e-9, rtol=0)


def _open_viewports(camera, headless, stage, *, head_preview=True):
    from omni.kit.viewport.utility import create_viewport_window, get_active_viewport
    from pxr import Sdf, UsdRender

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("Isaac Sim did not create its main viewport")
    viewport.camera_path = Sdf.Path(CAMERAS[camera])
    if not head_preview and camera == "overview":
        if headless:
            viewport.updates_enabled = False
        return viewport, None

    settings = UsdRender.Settings.Get(stage, "/World/HeadRenderSettings")
    resolution = tuple(settings.GetResolutionAttr().Get())
    head = None
    cameras = [viewport] if camera == "head" else []
    if head_preview:
        head = create_viewport_window("T1 Head Camera · RealSense D435i", width=440,
                                      height=round(440 * resolution[1] / resolution[0]) + 60,
                                      position_x=950, position_y=125, camera_path=Sdf.Path(CAMERAS["head"]))
        if head is None:
            raise RuntimeError("Isaac Sim could not create the T1 head camera viewport")
        cameras.append(head.viewport_api)
    for api in cameras:
        _configure_head_viewport(api, settings)
    if headless:
        viewport.updates_enabled = False
        if head is not None:
            head.viewport_api.updates_enabled = False
    return viewport, head


def _configure_head_viewport(api, settings):
    from pxr import UsdRender

    api.fill_frame = False
    api.resolution_scale = 1.0
    api.resolution = tuple(settings.GetResolutionAttr().Get())
    # Kit renders each viewport through its own product in the session layer.
    product = UsdRender.Product.Get(settings.GetPrim().GetStage(), api.render_product_path)
    if not product:
        raise RuntimeError(f"Missing viewport render product at {api.render_product_path}")
    product.CreatePixelAspectRatioAttr().Set(settings.GetPixelAspectRatioAttr().Get())
    product.CreateAspectRatioConformPolicyAttr().Set(settings.GetAspectRatioConformPolicyAttr().Get())


class PlaybackPanels:
    def __init__(self, context, calibration, training_env=None):
        from omni import ui

        self.training_label = ("All training environments" if training_env == "all"
                               else f"Training environment {training_env}")
        title = "T1 Camera Mount" if calibration is not None else "T1 Training"
        self.mount = ui.Window(title, width=370, height=249 if calibration is not None else 85)
        with self.mount.frame, ui.VStack(spacing=5):
            self.status = ui.Label("Waiting for policy poses…", height=22)
            self.traces = ui.Label("", height=56, visible=False) if calibration is not None else None
            if training_env is not None:
                self.connection = ui.Label(self.training_label, height=22)
            if calibration is not None:
                ui.Button("Select CameraMount", height=26, clicked_fn=lambda: context.get_selection().set_selected_prim_paths(
                    [MOUNT], True,
                ))
                ui.Button("Save mount", height=26, clicked_fn=lambda: self._apply(calibration.save, "Mount saved"))
                ui.Button("Reset to default", height=26, clicked_fn=lambda: self._apply(
                    lambda: calibration.apply(calibration.default), "Factory mount restored",
                ))
                self.message = ui.Label("Saved mount loaded" if calibration.loaded else "Factory mount", height=22)

    def _apply(self, action, success):
        try:
            action()
        except (OSError, RuntimeError, ValueError) as exc:
            self.message.text = str(exc)
        else:
            self.message.text = success

    def update(self, sample):
        position = f"frame {sample.get('control_frame', sample['frame'])}"
        if "update" in sample:
            position = f"update {sample['update']}  |  {position}"
        scene = (f"{sample['visible_world_count']:,} robots" if "world_count" in sample
                 else f"{sample['skill']}  {sample['stage']}")
        self.status.text = f"{scene}  |  {position}"
        if self.traces is not None:
            self.traces.visible = "trace_label" in sample
            if self.traces.visible:
                from shoumen.play_traces import LEGEND, FEET_LEGEND
                self.traces.text = f"{LEGEND}\n{FEET_LEGEND}\n{sample['trace_label']}"

    def set_training_status(self, state):
        label = f"{self.training_label}  |  {state}"
        if self.connection.text != label:
            self.connection.text = label


def _apply_training_command(path, timeline, last_token):
    try:
        with path.open(encoding="utf-8") as stream:
            stat = os.fstat(stream.fileno())
            token = (stat.st_ino, stat.st_mtime_ns)
            if token == last_token:
                return last_token, False
            command = stream.read().strip()
    except FileNotFoundError:
        return last_token, False

    if command == "toggle":
        command = "pause" if timeline.is_playing() else "resume"
    if command == "pause":
        timeline.pause()
    elif command == "resume":
        timeline.play()
    else:
        return token, False
    return token, True


def _apply_camera_command(path, camera, last_token):
    try:
        with path.open(encoding="utf-8") as stream:
            stat = os.fstat(stream.fileno())
            file_token = (stat.st_ino, stat.st_mtime_ns)
            if file_token == last_token:
                return last_token
            parts = stream.read().split()
    except FileNotFoundError:
        return last_token
    try:
        if len(parts) == 2 and parts[1] == "overview":
            camera.overview()
        elif len(parts) == 3 and parts[1] == "follow":
            camera.follow(int(parts[2]))
        else:
            raise ValueError("Expected '<token> overview' or '<token> follow <index>'")
    except ValueError as error:
        _log("kit_camera_command_error", error=str(error))
    else:
        _log("kit_camera_changed", command_token=parts[0], **camera.status())
    return file_token


def _check_mount_editor(prim, calibration):
    original = calibration.read()
    probe = {"translation_m": [0.35, -0.02, 0.16], "rotation_xyz_deg": [1.5, -2.5, 3.5]}
    try:
        with TemporaryDirectory(prefix="shoumen-mount-") as directory:
            saved = Path(directory) / "mount.json"
            calibration.apply(probe)
            calibration.save(saved)
            calibration.apply(calibration.default)
            assert calibration.read() == calibration.default
            reloaded = MountCalibration(prim, saved)
            assert reloaded.loaded and reloaded.read() == probe
    finally:
        calibration.apply(original)
    _log("kit_mount_roundtrip", default=calibration.default, restored=calibration.read(), saved_and_reloaded=probe)


def _run(app, args):
    import omni.timeline
    import omni.usd
    from pxr import Gf, UsdGeom

    context = omni.usd.get_context()
    if not context.open_stage(str(args.stage.resolve())):
        raise RuntimeError(f"Isaac Sim failed to open {args.stage}")
    app.update()
    stage = context.get_stage()
    if stage is None or Path(stage.GetRootLayer().realPath).resolve() != args.stage.resolve():
        raise RuntimeError(f"Isaac Sim failed to open {args.stage}")
    stage.SetEditTarget(stage.GetSessionLayer())
    training = args.training_all or args.training_env is not None
    cameras = {args.camera: CAMERAS[args.camera]} if training else CAMERAS
    for path in cameras.values():
        if not stage.GetPrimAtPath(path).IsA(UsdGeom.Camera):
            raise RuntimeError(f"Missing Isaac Sim camera {path}")
    calibration = None
    if not training or args.camera == "head":
        mount_prim = stage.GetPrimAtPath(MOUNT)
        calibration = MountCalibration(mount_prim, args.calibration)
    # Smoke tests validate the authored cameras and the live pose stream. Do
    # not create a second Hydra engine just to disable it during its first frame.
    viewport, head_window = _open_viewports(
        args.camera, args.headless_smoke, stage, head_preview=not training and not args.headless_smoke
    )
    command_path = args.control.with_name("command.txt")
    command_token = None
    camera = None
    camera_command_path = args.control.with_name("camera_command.txt")
    camera_command_token = None
    if args.training_all:
        if __package__:
            from .crowd_view import CrowdCamera
        else:
            from crowd_view import CrowdCamera

        camera = CrowdCamera(stage, viewport)
        if not args.overview:
            camera.follow(args.follow)
        camera_command_token = _apply_camera_command(camera_command_path, camera, camera_command_token)
    panels = PlaybackPanels(context, calibration, "all" if args.training_all else args.training_env)
    if args.headless_smoke and calibration is not None:
        _check_mount_editor(mount_prim, calibration)
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_looping(True)
    timeline.play()
    stream = PoseStream(stage, args.stream, crowd=args.training_all)
    received = 0
    last_control = None
    last_pose_at = None
    paused_at = None
    deadline = monotonic() + 35
    native_viewports = [str(viewport.camera_path)]
    if head_window is not None:
        native_viewports.append(str(head_window.viewport_api.camera_path))
    head_api = head_window.viewport_api if head_window is not None else None
    if args.camera == "head" and head_api is None:
        head_api = viewport
    head_settings = {}
    if head_api is not None:
        head_settings = dict(head_resolution=list(head_api.resolution),
                             head_pixel_aspect=stage.GetPrimAtPath(head_api.render_product_path).GetAttribute(
                                 "pixelAspectRatio").Get(),
                             calibration_loaded=calibration.loaded, mount=calibration.read())
    camera_status = camera.status() if camera is not None else {}
    if camera is not None:
        cameras["follow"] = str(camera.follow_path)
    _log("kit_ready", stage=str(args.stage.resolve()), cameras=cameras, native_viewports=native_viewports,
         primary_camera=camera_status.get("camera_mode", args.camera), headless=args.headless_smoke,
         **head_settings, **camera_status)
    while app.is_running():
        app.update()
        if training:
            command_token, changed = _apply_training_command(command_path, timeline, command_token)
            if changed:
                app.update()
        if camera is not None:
            camera_command_token = _apply_camera_command(camera_command_path, camera, camera_command_token)
        control = "play" if timeline.is_playing() else "pause"
        if control != last_control:
            _atomic_text(args.control, control + "\n")
            last_control = control
            if training:
                if control == "pause":
                    paused_at = monotonic()
                elif paused_at is not None:
                    deadline += monotonic() - paused_at
                    paused_at = None
                _log("kit_training_control", control=control, frame=stream.index)
        sample = stream.read() if not training or control == "play" else None
        if sample is not None:
            received += 1
            last_pose_at = monotonic()
            panels.update(sample)
            if camera is not None:
                camera.update()
            if args.headless_smoke:
                stream.check_base_pose(sample["base_pose_world_xyzw"])
                head_sample = {}
                if calibration is not None:
                    head_pose = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(CAMERAS["head"]))
                    head_sample = dict(mount=calibration.read(), head_position_world_m=list(head_pose.ExtractTranslation()),
                                       head_forward_world=list(head_pose.TransformDir(Gf.Vec3d(0, 0, -1))))
                camera_status = camera.status() if camera is not None else {}
                _log("kit_frame", **sample, **head_sample, **camera_status)
                if received >= 3:
                    timeline.stop()
                    if camera is not None:
                        context.close_stage()
                        app.update()
                    _log("kit_smoke_pass", received_frames=received, frame=sample["frame"], control=control)
                    return
        if training:
            training_status = "Waiting for frames…"
            if control == "pause":
                training_status = "Paused"
            elif last_pose_at is not None and monotonic() - last_pose_at < 5:
                training_status = "Live"
            panels.set_training_status(training_status)
        if args.headless_smoke and paused_at is None and monotonic() >= deadline:
            raise TimeoutError(f"Isaac Sim received {received} of 3 required pose frames")
    if args.headless_smoke:
        raise RuntimeError("Isaac Sim exited before the pose stream smoke check finished")


def _quit_smoke(status):
    import omni.kit.app

    # Run the Kit quit event through its normal update loop before tearing down extensions.
    kit = omni.kit.app.get_app()
    if kit.is_running():
        kit.post_quit(status)
        while kit.is_running():
            kit.update()
    return kit.shutdown() or status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "stream", "control", "calibration"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--camera", choices=CAMERAS, default="overview")
    parser.add_argument("--headless-smoke", action="store_true")
    training = parser.add_mutually_exclusive_group()
    training.add_argument("--training-env", type=int, help="Follow a live training environment")
    training.add_argument("--training-all", action="store_true", help="Follow all live training environments")
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--follow", type=int, nargs="?", help="Follow a world by index, defaulting to the center")
    camera.add_argument("--overview", action="store_true", help="Start with the full training field in view")
    args = parser.parse_args()
    if args.follow is not None and (not args.training_all or args.follow < 0):
        parser.error("--follow requires --training-all and a nonnegative index")
    # SimulationApp passes unknown process arguments to Kit.
    sys.argv[:] = sys.argv[:1]
    app = None
    status = 0
    try:
        import isaacsim

        # The Full desktop profile waits for a window's first rendered viewport frame.
        profile = "base.python" if args.headless_smoke else "full"
        experience = Path(isaacsim.__file__).parent / "apps" / f"isaacsim.exp.{profile}.kit"
        # Preserve USD-authored transforms and use the descriptor pool from Isaac Sim's tests.
        renderer_args = ["--/app/useFabricSceneDelegate=false", "--/rtx/descriptorSets=360000",
                         "--/rtx/reservedDescriptors=900000"]
        app = isaacsim.SimulationApp({"headless": args.headless_smoke, "hide_ui": False,
                                      "disable_viewport_updates": args.headless_smoke,
                                      "create_new_stage": False, "multi_gpu": False, "limit_cpu_threads": 4,
                                      "renderer": "RaytracedLighting", "sync_loads": False,
                                      "extra_args": renderer_args},
                                     experience=str(experience))
        _run(app, args)
    except Exception:
        status = 1
        print_exc()
    finally:
        try:
            _atomic_text(args.control, "stop\n")
        finally:
            if app is not None:
                if args.headless_smoke:
                    status = _quit_smoke(status)
                else:
                    app.close(wait_for_replicator=False, exit_code=status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
