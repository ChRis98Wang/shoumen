"""Write a self-contained visual USD stage from T1 Newton world poses."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

from shoumen.perception.d435i import D435I_PROFILE
from shoumen.perception.head_camera import MOUNT_POS_BASE, OPTICAL_TO_BASE_XYZW
from shoumen.soccer.shooting import BALL


T1_PATH = "/World/T1"
CAMERA_MOUNT_PATH = f"{T1_PATH}/BASELINK/CameraMount"
HEAD_CAMERA_PATH = f"{CAMERA_MOUNT_PATH}/HeadCamera"
OVERVIEW_CAMERA_PATH = "/World/Overview"
HEAD_RENDER_SETTINGS_PATH = "/World/HeadRenderSettings"


def _numbers(value, default):
    return tuple(map(float, value.split())) if value is not None else default


def _quat(xyzw, gf):
    x, y, z, w = map(float, xyzw)
    return gf.Quatd(w, gf.Vec3d(x, y, z))


def _mesh_attributes(geometry, vertices, faces, usd):
    gf, usd_geom, vt = usd
    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    geometry.CreatePointsAttr(vt.Vec3fArray.FromNumpy(vertices))
    geometry.CreateFaceVertexIndicesAttr(vt.IntArray.FromNumpy(faces.reshape(-1)))
    geometry.CreateFaceVertexCountsAttr(vt.IntArray(len(faces), faces.shape[1]))
    geometry.CreateExtentAttr([gf.Vec3f(*vertices.min(axis=0).tolist()), gf.Vec3f(*vertices.max(axis=0).tolist())])
    geometry.CreateSubdivisionSchemeAttr(usd_geom.Tokens.none)


def _color_material(stage, geometry, rgba, materials, pxr):
    gf, sdf, usd_geom, usd_shade = pxr
    rgb = gf.Vec3f(*rgba[:3])
    geometry.CreateDisplayColorPrimvar(usd_geom.Tokens.constant).Set([rgb])
    geometry.CreateDisplayOpacityPrimvar(usd_geom.Tokens.constant).Set([rgba[3]])
    if rgba not in materials:
        path = f"/World/Looks/Material_{len(materials)}"
        material = usd_shade.Material.Define(stage, path)
        shader = usd_shade.Shader.Define(stage, f"{path}/Preview")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", sdf.ValueTypeNames.Color3f).Set(rgb)
        shader.CreateInput("roughness", sdf.ValueTypeNames.Float).Set(0.45)
        shader.CreateInput("opacity", sdf.ValueTypeNames.Float).Set(rgba[3])
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[rgba] = material
    usd_shade.MaterialBindingAPI.Apply(geometry.GetPrim()).Bind(materials[rgba])


def _robot(stage, urdf, names, poses, color, *, root_path=T1_PATH, simplify=None):
    from pxr import Gf, Tf, Usd, UsdGeom, Vt
    import trimesh

    root = ET.parse(urdf).getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    if "BASELINK" not in names:
        raise ValueError("Replay poses must include the T1 BASELINK")
    missing = {name for name, link in links.items() if link.findall("visual")} - set(names)
    if missing:
        raise ValueError(f"Replay poses are missing URDF links: {', '.join(sorted(missing))}")
    prim_names = [Tf.MakeValidIdentifier(name) for name in names]
    if len(set(prim_names)) != len(prim_names):
        raise ValueError("Replay body names must map to distinct USD prim names")

    definitions = {item.get("name"): item for item in root.findall("material")}
    meshes = {}
    UsdGeom.Xform.Define(stage, root_path)
    for index, (name, prim_name) in enumerate(zip(names, prim_names, strict=True)):
        path = f"{root_path}/{prim_name}"
        link_xform = UsdGeom.Xform.Define(stage, path)
        translate = link_xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        orient = link_xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        for frame, pose in enumerate(poses[:, index]):
            sample = Usd.TimeCode(frame) if len(poses) > 1 else Usd.TimeCode.Default()
            translate.Set(Gf.Vec3d(*map(float, pose[:3])), sample)
            orient.Set(_quat(pose[3:], Gf).GetNormalized(), sample)

        if name not in links:
            continue
        for number, visual in enumerate(links[name].findall("visual")):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                raise ValueError(f"Expected a mesh for {name} visual {number}")
            filename = urdf.parent / mesh.attrib["filename"]
            filename = filename.resolve(strict=True)
            visual_path = f"{path}/Visual_{number}"
            xform = UsdGeom.Xform.Define(stage, visual_path)
            origin = visual.find("origin")
            if origin is not None:
                xyz = _numbers(origin.get("xyz"), (0, 0, 0))
                rpy = _numbers(origin.get("rpy"), (0, 0, 0))
                xform.AddTranslateOp().Set(Gf.Vec3d(*xyz))
                xform.AddRotateXYZOp().Set(Gf.Vec3f(*map(math.degrees, rpy)))
            scale = _numbers(mesh.get("scale"), (1, 1, 1))
            xform.AddScaleOp().Set(Gf.Vec3f(*scale))

            geometry = UsdGeom.Mesh.Define(stage, f"{visual_path}/Mesh")
            if filename in meshes:
                geometry.GetPrim().GetReferences().AddInternalReference(meshes[filename])
            else:
                data = trimesh.load_mesh(filename)
                if simplify is not None:
                    data = simplify(data)
                _mesh_attributes(geometry, data.vertices, data.faces, (Gf, UsdGeom, Vt))
                meshes[filename] = geometry.GetPath()

            material = visual.find("material")
            swatch = material.find("color") if material is not None else None
            if swatch is None and material is not None and material.get("name") in definitions:
                swatch = definitions[material.get("name")].find("color")
            color(geometry, _numbers(swatch.get("rgba") if swatch is not None else None,
                                     (0.65, 0.68, 0.72, 1)))


def _cameras(stage, base, profile=D435I_PROFILE):
    from pxr import Gf, UsdGeom

    overview = UsdGeom.Camera.Define(stage, OVERVIEW_CAMERA_PATH)
    origin = Gf.Vec3d(float(base[0]), float(base[1]), 0)
    eye = origin + Gf.Vec3d(2.20, -2.20, 1.40)
    target = origin + Gf.Vec3d(0.32, 0, 0.32)
    overview.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
    overview.CreateHorizontalApertureAttr(0.36)
    overview.CreateVerticalApertureAttr(0.2025)
    overview.CreateFocalLengthAttr(0.41)
    overview.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {"Perspective": {"position": eye, "target": target},
                           "boundCamera": OVERVIEW_CAMERA_PATH},
    }
    if profile is not None:
        _head_camera(stage, CAMERA_MOUNT_PATH, HEAD_RENDER_SETTINGS_PATH, profile)


def _head_camera(stage, mount_path, settings_path, profile):
    from pxr import Gf, Sdf, UsdGeom, UsdRender

    mount = UsdGeom.Xform.Define(stage, mount_path)
    mount.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*MOUNT_POS_BASE))
    mount.AddRotateXYZOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Vec3f(0))
    head = UsdGeom.Camera.Define(stage, mount.GetPath().AppendChild("HeadCamera"))
    head.GetPrim().SetDisplayName("RealSense D435i (depth optical frame)")
    # USD's local axes are right/up/back, a half-turn about optical X away from ROS.
    optical_from_usd = Gf.Quatd(0, Gf.Vec3d(1, 0, 0))
    head.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        _quat(OPTICAL_TO_BASE_XYZW, Gf) * optical_from_usd
    )
    # Aperture and focal length are tenths of a stage unit. Preserve the pinhole ratios.
    sensor_width = 0.36
    focal = sensor_width * profile.fx / profile.width
    sensor_height = focal * profile.height / profile.fy
    head.CreateHorizontalApertureAttr(sensor_width)
    head.CreateVerticalApertureAttr(sensor_height)
    head.CreateFocalLengthAttr(focal)
    # RealSense uses integer pixel centers and image Y down. USD film Y points up.
    head.CreateHorizontalApertureOffsetAttr(sensor_width * (0.5 - (profile.cx + 0.5) / profile.width))
    head.CreateVerticalApertureOffsetAttr(sensor_height * ((profile.cy + 0.5) / profile.height - 0.5))
    head.CreateClippingRangeAttr(Gf.Vec2f(0.025, 50.0))
    # RTX can conform a standard USD camera to square pixels. Its native OpenCV
    # lens accepts independent focal lengths and a principal point in pixels.
    prim = head.GetPrim()
    prim.AddAppliedSchema("OmniLensDistortionOpenCvPinholeAPI")
    prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token, custom=False).Set("opencvPinhole")
    lens = "omni:lensdistortion:opencvPinhole:"
    prim.CreateAttribute(lens + "imageSize", Sdf.ValueTypeNames.Int2, custom=False).Set(
        Gf.Vec2i(profile.width, profile.height)
    )
    for key in ("fx", "fy", "cx", "cy"):
        prim.CreateAttribute(lens + key, Sdf.ValueTypeNames.Float, custom=False).Set(getattr(profile, key))
    render = UsdRender.Settings.Define(stage, settings_path)
    render.CreateCameraRel().SetTargets([head.GetPath()])
    render.CreateResolutionAttr(Gf.Vec2i(profile.width, profile.height))
    render.CreatePixelAspectRatioAttr(profile.fy / profile.fx)
    render.CreateAspectRatioConformPolicyAttr(UsdRender.Tokens.adjustPixelAspectRatio)
    return head, render


def _field(stage, color):
    from pxr import Gf, UsdGeom, Vt

    ground = UsdGeom.Mesh.Define(stage, "/World/Field")
    corners = ((-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0))
    _mesh_attributes(ground, corners, ((0, 1, 2, 3),), (Gf, UsdGeom, Vt))
    color(ground, (0.19, 0.32, 0.24, 1.0))

    grid = UsdGeom.BasisCurves.Define(stage, "/World/FieldGrid")
    lines = []
    for axis in range(-10, 11):
        offset = axis * 0.5
        lines.extend(((offset, -5, 0.002), (offset, 5, 0.002),
                      (-5, offset, 0.002), (5, offset, 0.002)))
    grid.CreateTypeAttr(UsdGeom.Tokens.linear)
    grid.CreatePointsAttr([Gf.Vec3f(*point) for point in lines])
    grid.CreateCurveVertexCountsAttr([2] * (len(lines) // 2))
    grid.CreateWidthsAttr([0.008])
    grid.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    color(grid, (0.3, 0.43, 0.35, 1.0))

    UsdGeom.Scope.Define(stage, "/World/Markers")
    ball = UsdGeom.Sphere.Define(stage, "/World/Markers/orange_ball")
    ball.CreateRadiusAttr(BALL.radius)
    ball.AddTranslateOp().Set(Gf.Vec3d(1.70, 0, 0.15))
    color(ball, (1.0, 0.35, 0.035, 1.0))

    for name, position, rgba in (
        ("blue_left", (1.73, 0.47, 0.65), (0.08, 0.32, 1.0, 1.0)),
        ("yellow_right", (1.73, -0.47, 0.28), (1.0, 0.96, 0.04, 1.0)),
    ):
        marker = UsdGeom.Cube.Define(stage, f"/World/Markers/{name}")
        marker.CreateSizeAttr(2.0)
        marker.AddTranslateOp().Set(Gf.Vec3d(*position))
        marker.AddScaleOp().Set(Gf.Vec3f(0.028, 0.055, 0.085))
        color(marker, rgba)

    _lights(stage)


def _lights(stage):
    from pxr import Gf, UsdLux

    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(3000.0)
    sun.CreateAngleAttr(3.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(32, 28, 15))
    sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
    sky.CreateIntensityAttr(1200.0)


def write_replay(output, urdf, body_names, poses, fps=30, *, camera_profile=D435I_PROFILE):
    """Write Newton poses [frame, body, xyz+xyzw]; a single frame authors defaults."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    output = Path(output).absolute()
    if output.suffix.lower() not in (".usd", ".usda", ".usdc"):
        raise ValueError("USD replay output must use .usd, .usda or .usdc")
    names = [str(name).rsplit("/", 1)[-1] for name in body_names]
    poses = np.asarray(poses)
    if poses.ndim != 3 or poses.shape[1:] != (len(names), 7) or not len(poses):
        raise ValueError("Replay poses must have shape [nonempty frames, bodies, 7]")
    if not np.isfinite(poses).all() or np.any(np.linalg.norm(poses[..., 3:], axis=-1) < 1e-12):
        raise ValueError("Replay poses need finite positions and nonzero quaternions")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Replay FPS must be positive and finite")

    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetFramesPerSecond(fps)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(poses) - 1)
    stage.SetInterpolationType(Usd.InterpolationTypeLinear)
    materials = {}

    def color(geometry, rgba):
        _color_material(stage, geometry, rgba, materials, (Gf, Sdf, UsdGeom, UsdShade))

    _robot(stage, Path(urdf), names, poses, color)
    _cameras(stage, poses[0, names.index("BASELINK")], profile=camera_profile)
    _field(stage, color)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".shoumen-usd-", dir=output.parent) as directory:
        pending = Path(directory) / output.name
        if not stage.GetRootLayer().Export(str(pending)):
            raise RuntimeError(f"Could not export USD replay to {output}")
        pending.replace(output)
    return output
