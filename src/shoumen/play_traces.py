"""Play-only, non-colliding USD guides. Geometry never enters the Newton model."""

from contextlib import contextmanager
from dataclasses import dataclass
import math

import numpy as np

from shoumen.learning.bezier import bezier
from shoumen.learning.bezier_reward import ACTION_STEPS
from shoumen.learning.front_pair import gap_target_for_phase
from shoumen.learning.motion import SIDESTEP, STAND


CURVE = (0.025, 0.72, 1.0)
ACTUAL = (1.0, 0.76, 0.025)
LEFT = (0.05, 1.0, 0.32)
RIGHT = (1.0, 0.12, 0.32)
LEGEND = "Cyan: reference   /   Gold: measured path"
FEET_LEGEND = "Rings: targets   /   Green: FL   /   Pink: FR"


@dataclass
class TraceFrame:
    points: np.ndarray
    toes: np.ndarray
    yaw: float
    step: int
    skill: int
    side: int
    command: float
    initial: float

    def pack(self):
        return np.concatenate((self.points.ravel(), self.toes.ravel(),
                               [self.yaw, self.step, self.skill, self.side, self.command, self.initial]))

    @classmethod
    def unpack(cls, v):
        return cls(v[:15].reshape(5, 3), v[15:21].reshape(2, 3), float(v[21]),
                   int(v[22]), int(v[23]), int(v[24]), float(v[25]), float(v[26]))

    @property
    def measured(self):
        if self.command < 0 and self.skill == SIDESTEP:
            return self.toes[int(self.side < 0)]
        return self.toes.mean(0)

    def references(self):
        phase = min(1., max(0., self.step / ACTION_STEPS))
        center = bezier(self.points, phase)[0]
        if self.command < 0:
            return center, None
        gap = gap_target_for_phase(self.skill, phase, self.command, initial_gap_m=self.initial)
        half = .5 * gap * np.array([-math.sin(self.yaw), math.cos(self.yaw), 0.])
        return center, np.stack((center + half, center - half))


def native_frames(env, count, measured=None):
    """Take a single batched transfer. Only scene drawing uses scene coordinates."""
    import torch

    core, body = env.core, env.body
    s = slice(0, count)
    measured = body.feedback() if measured is None else measured
    world = core._points[s] @ body.axes[s].transpose(1, 2) + body.origin[s, None]
    legacy = world.new_full((count,), -1.)
    values = torch.stack((measured.rpy[s, 2], core._frame[s] - core._start[s], core.skill_ids[s],
                          core._side[s], getattr(core, "_gap_command", legacy)[s],
                          getattr(core, "_initial_gap", legacy)[s]), 1)
    packed = torch.cat((world.flatten(1), measured.toe_positions[s].flatten(1), values), 1)
    return [TraceFrame.unpack(row) if np.isfinite(row).all() else None for row in packed.cpu().numpy()]


def scalar_frame(env, info):
    robot = env.core
    if hasattr(env, "task") and hasattr(env.task, "_gap_command"):
        core = env.task
        points = core._points[0].numpy()
        step = int((core._frame - core._start).item())
        command, initial = core._gap_command.item(), core._initial_gap.item()
    else:
        points, step = robot.points, robot.frame - robot.start
        command = initial = -1.
    return TraceFrame(points @ robot.axes.T + robot.origin, info["toe_xyz_m"] @ robot.axes.T + robot.origin,
                      info["rpy_rad"][2], step, robot.skill, robot.side, command, initial)


class _Line:
    def __init__(self, stage, path, color, width):
        from pxr import UsdGeom
        obj = UsdGeom.BasisCurves.Define(stage, path)
        obj.CreateTypeAttr(UsdGeom.Tokens.linear)
        obj.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        obj.CreateDisplayColorAttr([color])
        obj.CreateWidthsAttr([width])
        obj.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        self.points = obj.CreatePointsAttr()
        self.counts = obj.CreateCurveVertexCountsAttr()
        self.size = None

    def set(self, points):
        from pxr import Vt
        if self.size != len(points):
            self.size = len(points)
            self.counts.Set([self.size] if self.size else [])
        self.points.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)))


def _dot(stage, path, color, radius):
    from pxr import UsdGeom
    marker = UsdGeom.Sphere.Define(stage, path)
    marker.CreateRadiusAttr(radius)
    marker.CreateDisplayColorAttr([color])
    return marker.AddTranslateOp()


class LaneTrace:
    def __init__(self, stage, root):
        from pxr import UsdGeom
        self.group = UsdGeom.Xform.Define(stage, root)
        self.curve = _Line(stage, root+"/TargetBezier", CURVE, .015)
        self.path = _Line(stage, root+"/MeasuredPath", ACTUAL, .014)
        self.error = _Line(stage, root+"/MidpointError", (1., .36, .06), .006)
        self.mid = _dot(stage, root+"/TargetMidpoint", CURVE, .021)
        self.now = _dot(stage, root+"/MeasuredMidpoint", ACTUAL, .022)
        self.pair = UsdGeom.Xform.Define(stage, root+"/Pair")
        self.toes = [_dot(stage, root+"/Pair/"+name, rgb, .028)
                     for name, rgb in (("MeasuredFL", LEFT), ("MeasuredFR", RIGHT))]
        self.rings = [_Line(stage, root+"/Pair/Reference"+side, CURVE, .008) for side in ("FL", "FR")]
        self.bridge = _Line(stage, root+"/Pair/ReferenceGap", CURVE, .006)
        self.actual_gap = _Line(stage, root+"/Pair/MeasuredGap", ACTUAL, .004)
        a = np.linspace(0., 2. * math.pi, 29)
        self.circle = .045 * np.stack((np.cos(a), np.sin(a)), axis=1)
        self.max_samples = 0
        self.clear()

    def clear(self):
        self.group.GetVisibilityAttr().Set("invisible")
        self.trail = []
        self.control = None
        self.step = None
        self.label = "Waiting for a command"

    def update(self, sample):
        from pxr import Gf

        if sample is None or sample.skill == STAND:
            if self.control is not None:
                self.clear()
            return self.label
        if self.control is None or (self.step is not None and sample.step < self.step) or not np.array_equal(
                self.control, sample.points):
            self.group.GetVisibilityAttr().Set("inherited")
            self.control = sample.points.copy()
            self.curve.set(bezier(self.control, np.linspace(0., 1., 65))[0])
            self.trail = []
            self.path.set([])
            self.step = None
            self.pair.GetVisibilityAttr().Set("inherited" if sample.command >= 0. else "invisible")
        if sample.step > ACTION_STEPS:
            return "End   " + self.label
        goal, pair = sample.references()
        point = sample.measured
        if sample.step >= 0 and self.step != sample.step:
            self.trail.append(point.copy())
            self.max_samples = max(self.max_samples, len(self.trail))
            if len(self.trail) > 1:
                self.path.set(self.trail)
        self.step = sample.step
        self.mid.Set(Gf.Vec3d(*goal.tolist()))
        self.now.Set(Gf.Vec3d(*point.tolist()))
        self.error.set([point, goal])
        self.label = f"Error {100*np.linalg.norm(point-goal):.1f} cm"
        if pair is not None:
            # Two reconstructed references, not independent Cartesian commands.
            self.bridge.set(pair)
            self.actual_gap.set(sample.toes)
            plane = np.array([[math.cos(sample.yaw), math.sin(sample.yaw), 0.], [0., 0., 1.]])
            for idx in range(2):
                self.toes[idx].Set(Gf.Vec3d(*sample.toes[idx].tolist()))
                self.rings[idx].set(pair[idx] + self.circle @ plane)
            g = 100 * np.linalg.norm(pair[0] - pair[1])
            actual = 100 * np.linalg.norm(sample.toes[0] - sample.toes[1])
            self.label += f"   Gap {g:.1f} / {actual:.1f} cm"
        return self.label


class PlannerGuides:
    """Sample each 50 Hz control window before a 10 Hz planner autoreset."""

    def __init__(self, env, lanes):
        self.env = env
        self.lanes = lanes
        self.label = None

    def reset(self, ids):
        for i in ids.tolist():
            if i < len(self.lanes):
                self.lanes[i].clear()
                if self.label is not None and i == 0:
                    self.label.text = self.lanes[i].label

    def update(self, measured):
        frames = native_frames(self.env, len(self.lanes), measured)
        for i, (guide, frame) in enumerate(zip(self.lanes, frames, strict=True)):
            text = guide.update(frame)
            if self.label is not None and i == 0:
                self.label.text = text


@contextmanager
def play_traces(stage, count):
    """Use a session layer only, so previews and training assets stay separate."""
    from pxr import Usd, UsdGeom
    root = "/World/T1PlayGuides"
    if stage.GetPrimAtPath(root):
        raise RuntimeError("T1 play guides are already open")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        UsdGeom.Scope.Define(stage, root)
        try:
            yield [LaneTrace(stage, root+f"/env_{i}") for i in range(count)]
        finally:
            stage.RemovePrim(root)
