"""Export six T1 reference clips and a self-contained Isaac Sim pose stage."""

from argparse import ArgumentParser
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.learning.bezier import MOTION_DURATION
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, SKILL_NAMES
from shoumen.learning.video_motion import KEYFRAMES, REFERENCE_FINGERPRINT, SOURCE_SHA256, SOURCE_URL, sample


SKILLS = (SIDESTEP, DIVE, JUMP)
RATES = (30, 120)
SIDES = ((1, "left"), (-1, "right"))


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_clips(urdf):
    import newton
    import warp as wp
    from shoumen.assets.t1_body import BASE_HEIGHT_M, FOOT_LINKS, LEG_JOINTS, LEGS, STANDING, T1Body

    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        robot = T1Body(builder, urdf, base_position=(0, 0, BASE_HEIGHT_M), include_camera_site=False)
        root_index, = [builder.joint_q_start[j] for j, kind in enumerate(builder.joint_type)
                       if kind == newton.JointType.FREE]
        model = builder.finalize(device="cpu")
        state = model.state()
        positions = state.joint_q.numpy().copy()
        links = {link.attrib["name"]: link for link in ET.parse(urdf).getroot().findall("link")}
        centers = [np.fromstring(links[name].find("collision/origin").attrib["xyz"], sep=" ")
                   for name in FOOT_LINKS]
        limb_ids = [[robot.body_ids[f"{leg}_{segment}_Link"] for segment in ("HIP_ROLL", "KNEE")]
                    for leg in LEGS]
        clips = {}
        for skill in SKILLS:
            for side, label in SIDES:
                for rate in RATES:
                    steps = round(MOTION_DURATION * rate)
                    measurements = []
                    for index in range(steps + 1):
                        phase = index / steps
                        pose = sample(skill, side, phase, STANDING, BASE_HEIGHT_M, (0., 0., 0.))
                        xyz = [*pose.base_xy_offset, pose.base_height]
                        quat = tuple(wp.quat_rpy(*map(float, pose.base_rpy)))
                        positions[root_index:root_index + 3] = xyz
                        positions[root_index + 3:root_index + 7] = quat
                        positions[robot.leg_q] = pose.joint_position
                        state.joint_q.assign(positions)
                        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                        bodies = state.body_q.numpy()
                        soles = []
                        for link, center in zip(robot.support_link_ids, centers, strict=True):
                            transform = wp.transform.from_buffer_copy(bodies[link])
                            soles.append(tuple(wp.transform_point(transform, wp.vec3(*center))))
                        limbs = [[*bodies[hip, :3].tolist(), *bodies[knee, :3].tolist(), *sole]
                                 for (hip, knee), sole in zip(limb_ids, soles, strict=True)]
                        measurements.append({
                            "index": index, "time_s": round(index / rate, 9), "phase": phase,
                            "joint_position_rad": pose.joint_position.tolist(),
                            "base_position_m": xyz, "base_rpy_rad": pose.base_rpy.tolist(),
                            "base_quat_xyzw": list(quat), "front_toe_position_m": soles[:2],
                            "rear_wheel_center_m": soles[2:], "visual_legs_m": limbs,
                        })
                    for field, output in (("joint_position_rad", "joint_velocity_rad_s"),
                                          ("base_position_m", "base_linear_velocity_m_s"),
                                          ("front_toe_position_m", "front_toe_velocity_m_s")):
                        velocity = np.gradient(np.asarray([frame[field] for frame in measurements]),
                                               1. / rate, axis=0, edge_order=2)
                        for frame, derivative in zip(measurements, velocity, strict=True):
                            frame[output] = derivative.tolist()
                    clips[(SKILL_NAMES[skill], label, rate)] = {
                        "schema_version": 1, "reference_fingerprint": REFERENCE_FINGERPRINT,
                        "skill": SKILL_NAMES[skill], "side": label, "side_sign": side, "sample_hz": rate,
                        "duration_s": MOTION_DURATION, "joint_names": list(LEG_JOINTS),
                        "front_toes": ["FL", "FR"], "rear_wheels": ["RL", "RR"], "samples": measurements,
                    }
    return clips


def write_stage(path, clips):
    from pxr import Gf, Usd, UsdGeom, UsdLux, Vt

    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetTimeCodesPerSecond(30)
    stage.SetFramesPerSecond(30)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(46)
    floor = UsdGeom.Cube.Define(stage, "/World/Ground")
    floor.CreateSizeAttr(1.)
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -.028))
    floor.AddScaleOp().Set(Gf.Vec3f(7, 6, .04))
    floor.CreateDisplayColorAttr([Gf.Vec3f(.055, .075, .095)])
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(650.)

    def box(path, center, dimensions, color):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*dimensions))
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    def camera(name, eye, target, focal_length):
        view = UsdGeom.Camera.Define(stage, f"/World/{name}")
        transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
        view.AddTransformOp().Set(transform)
        view.CreateFocalLengthAttr(focal_length)
        view.CreateClippingRangeAttr(Gf.Vec2f(.05, 100))

    colors = ((.22, .72, .94), (.93, .53, .24), (.42, .90, .60))
    names = ("Sidestep", "Dive", "Jump")
    for row, (name, color) in enumerate(zip(names, colors, strict=True)):
        lane_x = 1.75 * (1 - row)
        camera(name + "Pair", (lane_x + 2.2, -2.2, 1.8), (lane_x, 0, .30), 24.)
        for direction, side in SIDES:
            identity = name + side.capitalize()
            root = f"/World/{identity}"
            lane = UsdGeom.Xform.Define(stage, root)
            lane.AddTranslateOp().Set(Gf.Vec3d(lane_x, direction * 1.25, 0))
            box(root + "/Lane", (0, direction * .20, -.007), (1.43, 1.15, .01),
                tuple(value * .35 for value in color))
            body = UsdGeom.Xform.Define(stage, root + "/Body")
            translate = body.AddTranslateOp()
            orient = body.AddOrientOp()
            box(root + "/Body/Torso", (0, 0, 0), (.35, .19, .09), color)
            box(root + "/Body/Nose", (.196, 0, 0), (.065, .11, .052), (1., .94, .79))
            legs = UsdGeom.BasisCurves.Define(stage, root + "/Legs")
            legs.CreateTypeAttr(UsdGeom.Tokens.linear)
            legs.CreateCurveVertexCountsAttr([3] * 4)
            legs.CreateWidthsAttr([.025])
            legs.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            legs.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            points = legs.CreatePointsAttr()
            extent = legs.CreateExtentAttr()
            samples = clips[(name.lower(), side, 30)]["samples"]
            for time in (0, *range(15, 31), 46):
                frame = samples[min(15, max(0, time - 15))]
                translate.Set(Gf.Vec3d(*frame["base_position_m"]), time)
                x, y, z, w = frame["base_quat_xyzw"]
                orient.Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)), time)
                limbs = np.asarray(frame["visual_legs_m"]).reshape(-1, 3)
                points.Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in limbs]), time)
                extent.Set(Vt.Vec3fArray([Gf.Vec3f(*(limbs.min(axis=0) - .025)),
                                         Gf.Vec3f(*(limbs.max(axis=0) + .025))]), time)
    eye, target = (6.15, -7.25, 5.), (0., 0., .15)
    camera("Overview", eye, target, 30.)
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {"boundCamera": "/World/Overview",
                           "Perspective": {"position": Gf.Vec3d(*eye), "target": Gf.Vec3d(*target)}},
        "referenceFingerprint": REFERENCE_FINGERPRINT,
    }
    stage.GetRootLayer().Save()


def validate_archive(archive):
    from pxr import Usd

    with TemporaryDirectory() as root, ZipFile(archive) as bundle:
        root = Path(root)
        assert bundle.testzip() is None
        bundle.extractall(root)
        manifest = json.loads((root / "manifest.json").read_text())
        assert manifest["reference_fingerprint"] == REFERENCE_FINGERPRINT
        assert set(manifest["files"]) | {"manifest.json"} == set(bundle.namelist())
        for name, expected in manifest["files"].items():
            assert digest((root / name).read_bytes()) == expected, name
        for rate in RATES:
            for skill in SKILLS:
                for direction, side in SIDES:
                    stem = f"motions/{rate}hz/{SKILL_NAMES[skill]}-{side}.json"
                    clip = json.loads((root / stem).read_text())
                    frames = clip["samples"]
                    assert len(frames) == round(MOTION_DURATION * rate) + 1
                    assert clip["side_sign"] == direction and clip["sample_hz"] == rate
                    assert frames[0]["time_s"] == 0 and frames[-1]["time_s"] == MOTION_DURATION
                    assert frames[0]["joint_position_rad"] == frames[-1]["joint_position_rad"]
                    assert len(clip["joint_names"]) == len(frames[0]["joint_position_rad"]) == 12
        stage = Usd.Stage.Open(str(root / "t1-goalkeeper-skeleton.usda"))
        assert stage and not stage.GetRootLayer().GetExternalReferences()
        assert stage.GetTimeCodesPerSecond() == 30 and stage.GetEndTimeCode() == 46
        for name in ("Sidestep", "Dive", "Jump"):
            for side in ("Left", "Right"):
                prim = stage.GetPrimAtPath(f"/World/{name}{side}/Legs")
                assert prim.GetAttribute("points").GetNumTimeSamples() == 18


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/shoumen-t1-goalkeeper-motions-video-v1.zip")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    clips = make_clips(args.urdf)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        package = Path(directory) / "package"
        package.mkdir()
        for (skill, side, rate), clip in clips.items():
            write_json(package / f"motions/{rate}hz/{skill}-{side}.json", clip)
        write_json(package / "keyframes.json", {
            "reference_fingerprint": REFERENCE_FINGERPRINT,
            "source": {"url": SOURCE_URL, "sha256": SOURCE_SHA256, "timestamp_unit": "milliseconds"},
            "reference_side": "left", "mirrored_side": "right",
            "skills": {SKILL_NAMES[k]: [asdict(key) for key in keys] for k, keys in KEYFRAMES.items()},
        })
        write_stage(package / "t1-goalkeeper-skeleton.usda", clips)
        sources = {
            "README.md": "docs/VIDEO_PACKAGE.md", "schema.json": "docs/video_motion.schema.json",
            "VIDEO_REFERENCE.md": "docs/VIDEO_REFERENCE.md", "LICENSE": "LICENSE", "THIRD_PARTY.md": "THIRD_PARTY.md",
            "scripts/preview_reference.py": "scripts/preview_reference.py", "scripts/pack_motions.py": "scripts/pack_motions.py",
            "source/video_motion.py": "src/shoumen/learning/video_motion.py",
        }
        for dest, original in sources.items():
            (package / dest).parent.mkdir(parents=True, exist_ok=True)
            (package / dest).write_bytes((ROOT / original).read_bytes())
        write_json(package / "manifest.json", {
            "format": "shoumen-t1-goalkeeper-motions", "version": "video_v1", "sample_rates_hz": RATES,
            "reference_fingerprint": REFERENCE_FINGERPRINT, "t1_urdf_sha256": digest(args.urdf.read_bytes()),
            "files": {p.relative_to(package).as_posix(): digest(p.read_bytes())
                      for p in sorted(package.rglob("*")) if p.is_file()},
        })
        archive = Path(directory) / args.output.name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(package))
        validate_archive(archive)
        archive.replace(args.output)
    archive_digest = digest(args.output.read_bytes())
    args.output.with_suffix(args.output.suffix + ".sha256").write_text(f"{archive_digest}  {args.output.name}\n")
    print(f"{args.output}  SHA-256 {archive_digest}")


if __name__ == "__main__":
    main()
