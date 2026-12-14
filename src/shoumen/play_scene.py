"""Present native goalkeeper worlds in the running Kit scene."""

from contextlib import contextmanager
import math
from pathlib import Path

from shoumen.kit_view import MountCalibration, _configure_head_viewport
from shoumen.learning.motion import SKILL_NAMES
from shoumen.perception.usd_replay import _head_camera
from shoumen.soccer.shooting import BALL


_SKILL_COLORS = {
    "sidestep": (0.25, 0.76, 1.0),
    "dive": (1.0, 0.53, 0.23),
    "jump": (0.81, 0.60, 1.0),
}
_WAIT = ("Waiting", (0.58, 0.66, 0.76))
_ACTIVE = ("Active", (0.27, 0.92, 0.46))
_RECOVER = ("Recovery", (1.0, 0.79, 0.30))
_STAGES = {"wait": _WAIT, "skill": _ACTIVE, "active": _ACTIVE, "recover": _RECOVER, "recovery": _RECOVER}
_ROOT = "/World/ShoumenPlayback"


def _overview_camera(stage, path, origins, spacing):
    from pxr import Gf, Sdf, UsdGeom

    lower = tuple(map(min, zip(*origins, strict=True)))
    upper = tuple(map(max, zip(*origins, strict=True)))
    extent = max(2.0, upper[0] - lower[0] + spacing, upper[1] - lower[1] + spacing)
    center = Gf.Vec3d((upper[0] + lower[0]) * 0.5, (upper[1] + lower[1]) * 0.5, 0.17)
    target = center + extent * Gf.Vec3d(0.16, -0.135, 0.0)
    eye = target + extent * Gf.Vec3d(0.67, -0.74, 0.84)
    camera = UsdGeom.Camera.Define(stage, path)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(20.25)
    camera.CreateFocalLengthAttr(28.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.025, 1000.0))
    distance = (eye - target).GetLength()
    camera.CreateFocusDistanceAttr(distance)
    camera.GetPrim().CreateAttribute("omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d).Set(
        Gf.Vec3d(0, 0, -distance)
    )
    return camera


def _scene_markers(stage, root, skills, origins):
    from pxr import Gf, UsdGeom

    phases = []
    for skill, (x, y, z) in zip(skills, origins, strict=True):
        group = root.AppendChild(skill.capitalize())
        marker = UsdGeom.Cube.Define(stage, group.AppendChild("SkillColor"))
        marker.CreateSizeAttr(1.0)
        marker.AddTranslateOp().Set(Gf.Vec3d(x - 0.23, y - 0.72, z + 0.021))
        marker.AddScaleOp().Set(Gf.Vec3f(0.82, 0.075, 0.026))
        _display_color(marker, _SKILL_COLORS[skill])

        phase = UsdGeom.Sphere.Define(stage, group.AppendChild("PhaseColor"))
        phase.CreateRadiusAttr(0.083)
        phase.AddTranslateOp().Set(Gf.Vec3d(x + 0.31, y - 0.72, z + 0.095))
        phases.append(_display_color(phase, _WAIT[1]))
    return phases


def _display_color(geometry, rgb):
    from pxr import Gf, UsdGeom

    primvar = geometry.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant)
    primvar.Set([Gf.Vec3f(*rgb)])
    primvar.SetIndices([0])
    return primvar.GetAttr()


def _head_landmarks(stage, root, origin):
    from pxr import Gf, UsdGeom

    # These fixed targets sit beyond the front of the training tile. They have
    # no collision schema and stay still as the camera moves with BASELINK.
    group = UsdGeom.Xform.Define(stage, root)
    group.AddTranslateOp().Set(Gf.Vec3d(*origin))
    ball = UsdGeom.Sphere.Define(stage, root.AppendChild("OrangeBall"))
    ball.CreateRadiusAttr(BALL.radius)
    ball.AddTranslateOp().Set(Gf.Vec3d(1.30, 0, 0.32))
    _display_color(ball, (1.0, 0.25, 0.03))
    for name, position, rgb in (
        ("BlueLeft", (1.35, 0.39, 0.57), (0.04, 0.18, 1.0)),
        ("YellowRight", (1.35, -0.39, 0.23), (1.0, 0.83, 0.025)),
    ):
        target = UsdGeom.Cube.Define(stage, root.AppendChild(name))
        target.CreateSizeAttr(1.0)
        target.AddTranslateOp().Set(Gf.Vec3d(*position))
        target.AddScaleOp().Set(Gf.Vec3f(0.07, 0.15, 0.19))
        _display_color(target, rgb)


class _PlayView:
    def __init__(self, env, index, translate, orient, markers):
        self._robot = env.robot
        self._index = index
        self._body = self._robot.body_names.index("BASELINK")
        self._translate, self._orient, self._markers = translate, orient, markers
        self._pose = None
        self._state = [None] * len(markers)

    def _update_head(self):
        from pxr import Gf

        # Newton publishes moving links through Fabric. The USD camera rig uses
        # the runtime link tensor, whose quaternion is [x, y, z, w].
        pose = self._robot.data.body_link_pose_w.torch[self._index, self._body].tolist()
        if pose == self._pose or not all(map(math.isfinite, pose)) or sum(q * q for q in pose[3:]) < 1e-12:
            return
        x, y, z, qx, qy, qz, qw = pose
        self._translate.Set(Gf.Vec3d(x, y, z))
        self._orient.Set(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)).GetNormalized())
        self._pose = pose

    def update(self, stages, sides, episodes):
        """Refresh the native head camera and each skill's status."""
        from omni import ui
        from pxr import Gf

        self._update_head()
        for i, (stage, side, episode, label, marker) in enumerate(
            zip(stages, sides, episodes, self._labels, self._markers, strict=True)
        ):
            side, episode = int(side), int(episode)
            state = (stage, side, episode)
            if state == self._state[i]:
                continue
            phase, rgb = _STAGES.get(stage, (stage.capitalize(), _WAIT[1]))
            direction = "Left" if side > 0 else "Right"
            label.text = f"{phase}  ·  {direction}  ·  Episode {episode}"
            if self._state[i] is None or stage != self._state[i][0]:
                label.set_style({"color": ui.color(*rgb)})
                marker.Set([Gf.Vec3f(*rgb)])
            self._state[i] = state

    def update_traces(self, labels):
        for widget, text in zip(self._trace_labels, labels, strict=True):
            widget.text = text

    def _build_panel(self, frame, selection, mount_path, skills, head_skill, traces):
        from omni import ui

        with frame, ui.VStack(spacing=3):
            self._labels = []
            self._trace_labels = []
            if traces:
                from shoumen.play_traces import LEGEND, FEET_LEGEND
                ui.Label(LEGEND, height=18)
                ui.Label(FEET_LEGEND, height=18)
                ui.Label("Gap: reference / measured", height=18)
                ui.Separator(height=5)
            for i, skill in enumerate(skills):
                with ui.HStack(height=21, spacing=7):
                    ui.Label(f"{skill.capitalize()}  ·  env_{i}", width=122,
                             style={"color": ui.color(*_SKILL_COLORS[skill])})
                    self._labels.append(ui.Label("Waiting…"))
                if traces:
                    self._trace_labels.append(ui.Label("Waiting for a command", height=18))
            ui.Separator(height=6)
            ui.Label(f"D435i mount  ·  {head_skill.capitalize()}", height=19)
            ui.Button("Select CameraMount", height=23, clicked_fn=lambda: selection.set_selected_prim_paths(
                [str(mount_path)], True,
            ))
            with ui.HStack(height=23, spacing=4):
                ui.Button("Save mount", clicked_fn=lambda: self._edit_mount(self.calibration.save, "Mount saved"))
                ui.Button("Reset to default", clicked_fn=lambda: self._edit_mount(
                    lambda: self.calibration.apply(self.calibration.default), "Factory mount restored",
                ))
            self._message = ui.Label("Saved mount loaded" if self.calibration.loaded else "Factory mount", height=19)

    def _edit_mount(self, action, success):
        try:
            action()
        except (OSError, RuntimeError, ValueError) as exc:
            self._message.text = str(exc)
        else:
            self._message.text = success


@contextmanager
def play_scene(env, *, camera, calibration, camera_profile, head_skill, traces=True):
    """Add temporary native viewports and phase indicators to a live Newton environment."""
    import omni.usd
    from omni import ui
    from omni.kit.viewport.utility import create_viewport_window, get_active_viewport
    from pxr import Sdf, UsdGeom, UsdRender

    skills = tuple(SKILL_NAMES[skill] for skill in env.cfg.skills)
    if head_skill not in skills or camera not in ("overview", "head"):
        raise ValueError(f"Unknown playback camera or head skill: {camera!r}, {head_skill!r}")
    stage = env.sim.stage
    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("Playback requires an active Isaac Sim viewport")
    root = Sdf.Path(_ROOT)
    if stage.GetPrimAtPath(root):
        raise RuntimeError(f"Playback prim already exists at {root}")
    context = omni.usd.get_context()
    selection = context.get_selection()
    old_selection = selection.get_selected_prim_paths()
    edit_target = stage.GetEditTarget()
    old_camera = viewport.camera_path
    old_view_settings = None
    old_product_settings = []
    panel = head_window = None
    try:
        stage.SetEditTarget(stage.GetSessionLayer())
        origins = env.scene.env_origins.tolist()
        overview = _overview_camera(stage, root.AppendChild("Overview"), origins, env.cfg.scene.env_spacing)
        rig = UsdGeom.Xform.Define(stage, root.AppendChild("BASELINK"))
        rig.GetPrim().SetDisplayName(f"{head_skill.capitalize()} BASELINK camera rig")
        translate = rig.AddTranslateOp()
        orient = rig.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        mount_path = rig.GetPath().AppendChild("CameraMount")
        head, optics = _head_camera(stage, mount_path, root.AppendChild("HeadRenderSettings"), camera_profile)
        head.GetPrim().CreateAttribute("omni:kit:cameraLock", Sdf.ValueTypeNames.Bool).Set(True)
        markers = _scene_markers(stage, root.AppendChild("Skills"), skills, origins)
        head_index = skills.index(head_skill)
        _head_landmarks(stage, root.AppendChild("HeadCameraLandmarks"), origins[head_index])
        view = _PlayView(env, head_index, translate, orient, markers)
        view.calibration = MountCalibration(stage.GetPrimAtPath(mount_path), Path(calibration).expanduser())
        view.viewport = viewport
        view.cameras = {"overview": overview.GetPath(), "head": head.GetPath()}
        view._update_head()

        viewport.camera_path = view.cameras[camera]
        if camera == "head":
            old_view_settings = (viewport.full_resolution, viewport.resolution_scale, viewport.fill_frame)
            product = UsdRender.Product.Get(stage, viewport.render_product_path)
            if product:
                old_product_settings = [(attr, attr.Get()) for attr in (
                    product.GetPixelAspectRatioAttr(), product.GetAspectRatioConformPolicyAttr(),
                )]
            _configure_head_viewport(viewport, optics)
        desktop_width = ui.Workspace.get_main_window_width()
        width = min(440, max(260, round(desktop_width * 0.24)))
        height = round(width * camera_profile.height / camera_profile.width) + 60
        head_window = create_viewport_window(
            f"T1 Head Camera · {head_skill.capitalize()}",
            width=width, height=height,
            position_x=max(0, round(desktop_width) - width - 28), position_y=104,
            camera_path=head.GetPath(),
        )
        if head_window is None:
            raise RuntimeError("Isaac Sim could not create the T1 head camera preview")
        view.head_window = head_window
        _configure_head_viewport(head_window.viewport_api, optics)

        panel_width = max(370 if traces else 330, width)
        panel_height = 350 if traces else 207
        panel_height -= (3 - len(skills)) * (42 if traces else 24)
        panel = ui.Window("T1 Skill Playback", width=panel_width, height=panel_height)
        panel.setPosition(max(0, round(desktop_width) - panel_width - 28), 104 + height + 12)
        view._build_panel(panel.frame, selection, mount_path, skills, head_skill, traces)
        selection.clear_selected_prim_paths()
        yield view
    finally:
        if panel is not None:
            panel.destroy()
        if head_window is not None:
            head_window.destroy()
        if viewport.camera_path and viewport.camera_path.HasPrefix(root):
            viewport.camera_path = old_camera
        if old_view_settings is not None:
            viewport.resolution, viewport.resolution_scale, viewport.fill_frame = old_view_settings
            for attr, value in old_product_settings:
                attr.Set(value)
        selection.set_selected_prim_paths(old_selection, False)
        stage.SetEditTarget(stage.GetSessionLayer())
        stage.RemovePrim(root)
        stage.SetEditTarget(edit_target)
