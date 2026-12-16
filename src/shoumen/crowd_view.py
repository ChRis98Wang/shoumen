"""Draw every live training world with shared T1 link geometry."""

import math
from pathlib import Path

import numpy as np

from shoumen.timing import CONTROL_HZ


CROWD_PATH = "/World/Robots"
PROTOTYPES_PATH = f"{CROWD_PATH}/Prototypes"
OVERVIEW_PATH = "/World/Overview"
FOLLOW_RIG_PATH = "/World/FollowRig"
FOLLOW_CAMERA_PATH = f"{FOLLOW_RIG_PATH}/Camera"
GRID_SPACING_M = 1.15
CAMERA_ASPECT = 16 / 9
CAMERA_TILT = 0.55
MAX_FACES_PER_VISUAL = 160


def _layout(count):
    # The slight tilt reduces the projected height of each row.
    columns = math.ceil(math.sqrt(count * CAMERA_ASPECT / math.hypot(1, CAMERA_TILT)))
    return columns, math.ceil(count / columns)


class CrowdCamera:
    """Translate a perspective camera's parent while Kit owns its local view."""

    def __init__(self, stage, viewport):
        from pxr import Gf, Sdf, UsdGeom

        self.viewport = viewport
        self.overview_path = Sdf.Path(OVERVIEW_PATH)
        self.follow_path = Sdf.Path(FOLLOW_CAMERA_PATH)
        instancer = UsdGeom.PointInstancer.Get(stage, CROWD_PATH)
        prototypes = instancer.GetPrototypesRel().GetTargets()
        self.world_count = instancer.GetPrim().GetCustomDataByKey("worldCount")
        self.body_count = len(prototypes)
        self.base_index = next(i for i, path in enumerate(prototypes) if path.name == "BASELINK")
        self.positions = instancer.GetPositionsAttr()
        self.invisible_ids = instancer.GetInvisibleIdsAttr()
        self.world_index = None
        self.last_position = None
        self.position = UsdGeom.Xform.Define(stage, FOLLOW_RIG_PATH).AddTranslateOp()
        camera = UsdGeom.Camera.Define(stage, FOLLOW_CAMERA_PATH)
        eye = Gf.Vec3d(1.45, -1.75, 0.85)
        target = Gf.Vec3d(0, 0, -0.08)
        offset = (eye - target).GetLength()
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
        camera.CreateProjectionAttr(UsdGeom.Tokens.perspective)
        camera.CreateHorizontalApertureAttr(36)
        camera.CreateVerticalApertureAttr(36 / CAMERA_ASPECT)
        camera.CreateFocalLengthAttr(48)
        camera.CreateFocusDistanceAttr(offset)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.025, 300))
        camera.GetPrim().CreateAttribute("omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d).Set(
            Gf.Vec3d(0, 0, -offset)
        )

    def follow(self, index=None):
        if index is None:
            columns, rows = _layout(self.world_count)
            index = min((rows // 2) * columns + columns // 2, self.world_count - 1)
        if not 0 <= index < self.world_count:
            raise ValueError(f"Follow index must be between 0 and {self.world_count - 1}")
        self.world_index = index
        self.update(force=True)
        self.viewport.camera_path = self.follow_path

    def overview(self):
        self.viewport.camera_path = self.overview_path

    def update(self, *, force=False):
        from pxr import Gf

        if self.world_index is None or (not force and self.viewport.camera_path != self.follow_path):
            return
        instance = self.world_index * self.body_count + self.base_index
        if instance in self.invisible_ids.Get():
            return
        position = tuple(self.positions.Get()[instance])
        if position != self.last_position:
            self.position.Set(Gf.Vec3d(*position))
            self.last_position = position

    def status(self):
        follow = self.viewport.camera_path == self.follow_path
        if follow:
            return {"camera_mode": "follow", "follow_index": self.world_index,
                    "follow_position_world_m": self.last_position}
        return {"camera_mode": "overview"}


class CrowdPoses:
    """Apply Newton pose arrays to all the instances in one USD change block."""

    def __init__(self, stage, count, names):
        from pxr import Tf, UsdGeom

        instancer = UsdGeom.PointInstancer.Get(stage, CROWD_PATH)
        if not instancer:
            raise ValueError(f"The training stage has no point instancer at {CROWD_PATH}")
        names = tuple(names)
        prototypes = [f"{PROTOTYPES_PATH}/{Tf.MakeValidIdentifier(name)}" for name in names]
        if instancer.GetPrototypesRel().GetTargets() != prototypes:
            raise ValueError("The training snapshot body names do not match the crowd prototypes")
        if instancer.GetPrim().GetCustomDataByKey("worldCount") != count:
            raise ValueError("The training snapshot world count changed")
        self.count = count
        self.names = names
        self.instancer = instancer
        self.offsets = np.zeros((count, 1, 3), dtype=np.float32)
        column_count, row_count = _layout(count)
        row, column = np.divmod(np.arange(count), column_count)
        self.offsets[:, 0, 0] = (column - (column_count - 1) / 2) * GRID_SPACING_M
        self.offsets[:, 0, 1] = ((row_count - 1) / 2 - row) * GRID_SPACING_M
        self.positions_attr = instancer.GetPositionsAttr()
        self.orientations_attr = instancer.GetOrientationsAttr()
        self.extent_attr = instancer.GetExtentAttr()
        self.invisible_ids_attr = instancer.GetInvisibleIdsAttr()
        self.has_hidden_worlds = bool(self.invisible_ids_attr.Get())

    def apply(self, poses, valid=None):
        from pxr import Sdf, Vt

        body_count = len(self.names)
        if poses.shape != (self.count, body_count, 7):
            raise ValueError("The training snapshot world count or pose shape changed")
        hidden_worlds = np.empty(0, dtype=np.int64)
        if valid is not None:
            if valid.shape != (self.count,) or valid.dtype.kind != "b":
                raise ValueError("Crowd validity must be a boolean value for each world")
            hidden_worlds = np.flatnonzero(~valid)
        positions = np.ascontiguousarray(poses[..., :3] + self.offsets, dtype=np.float32).reshape(-1, 3)
        # Vt stores quaternion components in XYZW order when populated from NumPy.
        orientations = np.ascontiguousarray(poses[..., 3:], dtype=np.float16).reshape(-1, 4)
        extent = np.stack((positions.min(axis=0) - 0.5, positions.max(axis=0) + 0.5))
        with Sdf.ChangeBlock():
            self.positions_attr.Set(Vt.Vec3fArray.FromNumpy(positions))
            self.orientations_attr.Set(Vt.QuathArray.FromNumpy(orientations))
            self.extent_attr.Set(Vt.Vec3fArray.FromNumpy(extent))
            if len(hidden_worlds) or self.has_hidden_worlds:
                invisible = (hidden_worlds[:, None] * body_count + np.arange(body_count)).ravel()
                self.invisible_ids_attr.Set(Vt.Int64Array.FromNumpy(invisible))
        self.has_hidden_worlds = bool(len(hidden_worlds))

    def check_sample(self, poses, valid):
        """Compare the first, middle and last worlds against authored USD data."""
        from pxr import Usd

        worlds = np.array([0, self.count // 2, self.count - 1])
        indices = (worlds[:, None] * len(self.names) + np.arange(len(self.names))).ravel()
        observed_positions = np.asarray(self.positions_attr.Get())[indices].reshape(len(worlds), -1, 3)
        observed_orientations = np.asarray(self.orientations_attr.Get())[indices].reshape(len(worlds), -1, 4)
        np.testing.assert_allclose(observed_positions, poses[worlds, :, :3] + self.offsets[worlds], atol=1e-5, rtol=0)
        np.testing.assert_allclose(observed_orientations, poses[worlds, :, 3:], atol=3e-4, rtol=0)
        mask = self.instancer.ComputeMaskAtTime(Usd.TimeCode.Default())
        if valid is not None and not valid.all():
            np.testing.assert_array_equal(mask, np.repeat(valid, len(self.names)))
        else:
            assert not mask


def _simplified_visual(mesh):
    if len(mesh.faces) <= MAX_FACES_PER_VISUAL:
        return mesh
    try:
        simplified = mesh.simplify_quadric_decimation(face_count=MAX_FACES_PER_VISUAL)
    except ImportError:
        simplified = None
    if simplified is not None and 0 < len(simplified.faces) <= MAX_FACES_PER_VISUAL:
        return simplified

    import trimesh

    # Disconnected triangles and open seams can prevent quadric decimation from reaching its target.
    # Preserve silhouettes with support points in evenly distributed directions.
    angle = np.arange(64) * (np.pi * (3 - np.sqrt(5)))
    z = np.linspace(-1, 1, len(angle))
    radius = np.sqrt(1 - z * z)
    directions = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))
    vertices = np.asarray(mesh.vertices)
    support = np.unique(np.argmax(vertices @ directions.T, axis=0))
    return trimesh.convex.convex_hull(vertices[support])


def _overview(stage, width, depth):
    from pxr import Gf, UsdGeom

    distance = max(width, depth, 4)
    target = Gf.Vec3d(0, 0, 0.3)
    eye = Gf.Vec3d(0, -distance * CAMERA_TILT, distance)
    camera = UsdGeom.Camera.Define(stage, OVERVIEW_PATH)
    camera.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
    height = 1.12 * max(depth / math.hypot(1, CAMERA_TILT), width / CAMERA_ASPECT)
    camera.CreateHorizontalApertureAttr(10 * height * CAMERA_ASPECT)
    camera.CreateVerticalApertureAttr(10 * height)
    camera.CreateFocusDistanceAttr((eye - target).GetLength())
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 4 * distance))
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {"Perspective": {"position": eye, "target": target},
                           "boundCamera": OVERVIEW_PATH},
    }


def _field(stage, columns, rows, color):
    from pxr import Gf, UsdGeom, Vt

    from shoumen.perception.usd_replay import _lights, _mesh_attributes

    width, depth = columns * GRID_SPACING_M, rows * GRID_SPACING_M
    x, y = width / 2, depth / 2
    ground = UsdGeom.Mesh.Define(stage, "/World/Field")
    _mesh_attributes(ground, ((-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)),
                     ((0, 1, 2, 3),), (Gf, UsdGeom, Vt))
    color(ground, (0.14, 0.22, 0.19, 1.0))

    lines = []
    for boundary in np.linspace(-x, x, columns + 1):
        lines.extend(((boundary, -y, 0.005), (boundary, y, 0.005)))
    for boundary in np.linspace(-y, y, rows + 1):
        lines.extend(((-x, boundary, 0.005), (x, boundary, 0.005)))
    grid = UsdGeom.BasisCurves.Define(stage, "/World/Grid")
    grid.CreateTypeAttr(UsdGeom.Tokens.linear)
    grid.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(lines, dtype=np.float32)))
    grid.CreateCurveVertexCountsAttr(Vt.IntArray(len(lines) // 2, 2))
    grid.CreateWidthsAttr([0.007])
    grid.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    color(grid, (0.22, 0.31, 0.27, 1.0))
    _lights(stage)
    _overview(stage, width, depth)


def write_crowd_stage(output, urdf, names, poses, valid=None):
    """Write one simplified mesh per T1 visual, instanced across the full pose array."""
    from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade, Vt

    from shoumen.perception.usd_replay import _color_material, _robot

    names = tuple(names)
    poses = np.asarray(poses)
    if (poses.ndim != 3 or poses.shape[1:] != (len(names), 7) or not len(poses)
            or not np.isfinite(poses).all()):
        raise ValueError("Crowd poses need a nonempty, finite [world, body, xyz+xyzw] array")
    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(CONTROL_HZ)
    stage.SetFramesPerSecond(CONTROL_HZ)
    stage.SetTimeCodesPerSecond(CONTROL_HZ)
    materials = {}

    def color(geometry, rgba):
        _color_material(stage, geometry, rgba, materials, (Gf, Sdf, UsdGeom, UsdShade))

    instancer = UsdGeom.PointInstancer.Define(stage, CROWD_PATH)
    instancer.GetPrim().SetCustomDataByKey("worldCount", len(poses))
    rest = np.zeros((1, len(names), 7))
    rest[..., 6] = 1
    _robot(stage, Path(urdf), names, rest, color, root_path=PROTOTYPES_PATH, simplify=_simplified_visual)
    instancer.CreatePrototypesRel().SetTargets(
        [f"{PROTOTYPES_PATH}/{Tf.MakeValidIdentifier(name)}" for name in names]
    )
    instancer.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.tile(np.arange(len(names), dtype=np.int32), len(poses))))
    CrowdPoses(stage, len(poses), names).apply(poses, valid)
    _field(stage, *_layout(len(poses)), color)
    if not stage.GetRootLayer().Export(str(output)):
        raise RuntimeError(f"Could not export crowd USD to {output}")
