"""Export the three video-guided T1 pose targets as a playable Isaac Sim USD."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.learning.bezier import MOTION_DURATION
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, SKILL_NAMES
from shoumen.perception.usd_replay import _color_material, _field, _robot


SAMPLE_HZ = 60


def reference_frames():
    """Include a hold on either side of each maneuver before resetting the lane."""
    count = round(MOTION_DURATION * SAMPLE_HZ)
    for side in (1, -1):
        yield from [(side, 0.0)] * (SAMPLE_HZ // 4)
        for step in range(count + 1):
            yield side, step / count
        yield from [(side, 1.0)] * (SAMPLE_HZ // 4)


def forward_kinematics(urdf):
    import newton
    import warp as wp
    from shoumen.assets.t1_body import BASE_HEIGHT_M, STANDING, T1Body
    from shoumen.learning.video_motion import sample

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    robot = T1Body(builder, urdf, base_position=(0, 0, BASE_HEIGHT_M), include_camera_site=False)
    root_index, = [builder.joint_q_start[j] for j, kind in enumerate(builder.joint_type)
                   if kind == newton.JointType.FREE]
    model = builder.finalize(device="cpu")
    state = model.state()
    coords = model.joint_q.numpy().copy()
    body_names = [name.rsplit("/", 1)[-1] for name in model.body_label]
    tracks = {}
    for skill in (SIDESTEP, DIVE, JUMP):
        frames = []
        for side, phase in reference_frames():
            pose = sample(skill, side, phase, STANDING, BASE_HEIGHT_M, (0., 0., 0.))
            coords[root_index:root_index + 3] = (*pose.base_xy_offset, pose.base_height)
            coords[root_index + 3:root_index + 7] = tuple(wp.quat_rpy(*map(float, pose.base_rpy)))
            coords[robot.leg_q] = pose.joint_position
            model.joint_q.assign(coords)
            newton.eval_fk(model, model.joint_q, model.joint_qd, state)
            frames.append(state.body_q.numpy().copy())
        tracks[SKILL_NAMES[skill]] = np.stack(frames)
    return body_names, tracks


def write_stage(output, urdf, slow_motion):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    from shoumen.learning.video_motion import REFERENCE_FINGERPRINT

    names, tracks = forward_kinematics(urdf)
    stage = Usd.Stage.CreateInMemory()
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetFramesPerSecond(SAMPLE_HZ / slow_motion)
    stage.SetTimeCodesPerSecond(SAMPLE_HZ / slow_motion)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(tracks["jump"]) - 1)
    materials = {}

    def color(geom, rgba):
        _color_material(stage, geom, rgba, materials, (Gf, Sdf, UsdGeom, UsdShade))

    # +Y is left for a robot that looks towards the camera (+X).
    for (name, frames), lane_y in zip(tracks.items(), (-1.45, 0, 1.45), strict=True):
        path = f"/World/{name.capitalize()}"
        _robot(stage, urdf, names, frames, color, root_path=path)
        UsdGeom.Xform(stage.GetPrimAtPath(path)).AddTranslateOp().Set(Gf.Vec3d(0, lane_y, 0))
    _field(stage, color)
    # The ball and colored camera-calibration landmarks belong to the policy play scene.
    stage.RemovePrim("/World/Markers")

    cameras = [("Overview", (4.4, -1.65, 1.55), (0, 0, .34), 29)]
    for name, lane_y in zip(tracks, (-1.45, 0, 1.45), strict=True):
        cameras.append((name.capitalize() + "Profile", (1.15, lane_y - 1.5, .78),
                        (.04, lane_y, .43), 31))
    for name, eye, target, focal_length in cameras:
        camera = UsdGeom.Camera.Define(stage, f"/World/{name}")
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(view.GetInverse())
        camera.CreateHorizontalApertureAttr(36)
        camera.CreateVerticalApertureAttr(20.25)
        camera.CreateFocalLengthAttr(focal_length)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.05, 100))
        distance = (Gf.Vec3d(*target) - Gf.Vec3d(*eye)).GetLength()
        camera.CreateFocusDistanceAttr(distance)
        camera.GetPrim().CreateAttribute("omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d).Set(
            Gf.Vec3d(0, 0, -distance))
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {"boundCamera": "/World/Overview",
                           "Perspective": {"position": Gf.Vec3d(*cameras[0][1]), "target": Gf.Vec3d(*cameras[0][2])}},
        "referenceFingerprint": str(REFERENCE_FINGERPRINT),
        "skillDurationSeconds": float(MOTION_DURATION),
        "slowMotion": float(slow_motion),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        temporary = Path(scratch) / output.name
        if not stage.GetRootLayer().Export(str(temporary)):
            raise RuntimeError(f"Could not write {output}")
        temporary.replace(output)


def play_stage(app, output, view, loops):
    import omni.timeline
    import omni.usd
    from omni import ui
    from omni.kit.viewport.utility import get_active_viewport

    context = omni.usd.get_context()
    if not context.open_stage(str(output)):
        raise RuntimeError(f"Isaac Sim could not open {output}")
    app.update()
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    viewport = get_active_viewport()
    timeline = omni.timeline.get_timeline_interface()
    rate = stage.GetTimeCodesPerSecond()
    end = stage.GetEndTimeCode()
    timeline.set_time_codes_per_second(rate)
    timeline.set_start_time(0)
    timeline.set_end_time(end / rate)
    timeline.set_current_time(0)
    timeline.set_looping(True)

    def switch(name):
        viewport.camera_path = "/World/" + ("Overview" if name == "overview" else name.capitalize() + "Profile")

    def advance(delta):
        timeline.pause()
        frame = round(timeline.get_current_time() * rate) + delta
        timeline.set_current_time(max(0, min(end, frame)) / rate)

    switch(view)
    panel = ui.Window("T1 Reference Motion", width=330, height=130)
    panel.position_x, panel.position_y = 980, 160
    with panel.frame, ui.VStack(spacing=3):
        status = ui.Label("Reference motion", height=22)
        with ui.HStack(height=23):
            for name in ("overview", "sidestep", "dive", "jump"):
                ui.Button(name.capitalize(), clicked_fn=lambda n=name: switch(n))
        with ui.HStack(height=23):
            ui.Button("Play", clicked_fn=timeline.play)
            ui.Button("Pause", clicked_fn=timeline.pause)
            ui.Button("-1 frame", clicked_fn=lambda: advance(-1))
            ui.Button("+1 frame", clicked_fn=lambda: advance(1))
    schedule = list(reference_frames())
    last_frame, completed = -1, 0
    print(f"Isaac Sim reference ready: {output} ({view}, {len(schedule)} timeline samples)", flush=True)
    timeline.play()
    while app.is_running() and (loops == 0 or completed < loops):
        app.update()
        frame = int(np.clip(round(timeline.get_current_time() * rate), 0, len(schedule) - 1))
        if frame != last_frame:
            if frame < last_frame and timeline.is_playing():
                completed += 1
            side, phase = schedule[frame]
            status.text = f"Reference   |   {'Left' if side > 0 else 'Right'}   |   Phase {phase:.2f}   |   Frame {frame}"
            last_frame = frame
    if loops:
        print(f"Completed {completed} reference timeline loops", flush=True)
    panel.visible = False


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/video_imitation_reference/t1-video-v1.usdc")
    parser.add_argument("--slow-motion", type=float, default=3, help="Viewer seconds per simulated second")
    parser.add_argument("--gui", action="store_true", help="Play and scrub the references in Isaac Sim")
    parser.add_argument("--view", choices=("overview", "sidestep", "dive", "jump"), default="overview")
    parser.add_argument("--loops", type=int, default=0, help="GUI replay loops; zero continues until closed")
    args = parser.parse_args()
    if not np.isfinite(args.slow_motion) or args.slow_motion <= 0:
        parser.error("--slow-motion must be positive and finite")
    if args.output.suffix.lower() not in (".usd", ".usdc", ".usda"):
        parser.error("--output must be a USD stage")
    if args.loops < 0:
        parser.error("--loops must be non-negative")
    output, urdf = args.output.resolve(), args.urdf.resolve(strict=True)
    if args.gui:
        from shoumen.kit_process import open_native_kit

        sys.argv[:] = sys.argv[:1]
        with open_native_kit("cuda:0", False, physics="newton") as app:
            write_stage(output, urdf, args.slow_motion)
            play_stage(app, output, args.view, args.loops)
    else:
        write_stage(output, urdf, args.slow_motion)
    print(args.output.resolve())
