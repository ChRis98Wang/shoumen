"""Kit camera follow for the native T1 training scene."""

from contextlib import contextmanager
import math


@contextmanager
def follow_training_world(sim, robot, env_index: int):
    """Move the camera parent with one robot while Kit edits the camera locally."""
    import omni.kit.app
    import omni.usd
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, Sdf, UsdGeom

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("T1 camera follow requires an active Isaac Lab viewport")
    body_index = robot.body_names.index("BASELINK")
    overview_path = viewport.camera_path
    rig_path = Sdf.Path("/World/TrainingFollowRig")
    camera_path = rig_path.AppendChild("Camera")
    rig_translate = UsdGeom.Xform.Define(sim.stage, rig_path).AddTranslateOp()
    camera = UsdGeom.Camera.Define(sim.stage, camera_path)
    eye = Gf.Vec3d(1.45, -1.75, 0.85)
    target = Gf.Vec3d(0, 0, -0.08)
    offset = (eye - target).GetLength()
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
    # Leave room for both front feet and a full landing in the default Kit dock.
    camera.CreateFocalLengthAttr(31.0)
    camera.CreateFocusDistanceAttr(offset)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.025, 1000))
    camera.GetPrim().CreateAttribute("omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d).Set(
        Gf.Vec3d(0, 0, -offset)
    )

    def update_target(_):
        if viewport.camera_path != camera_path:
            return
        xyz = robot.data.body_link_pose_w.torch[env_index, body_index, :3].tolist()
        if all(map(math.isfinite, xyz)):
            position = Gf.Vec3d(*xyz)
            if position != rig_translate.Get():
                rig_translate.Set(position)

    events = omni.kit.app.get_app().get_update_event_stream()
    subscription = events.create_subscription_to_pop(update_target, name="Shoumen T1 training camera")
    viewport.camera_path = camera_path
    joint = f"/World/envs/env_{env_index}/Robot/Physics/FL_KNEE_Joint"
    if sim.stage.GetPrimAtPath(joint).IsValid():
        omni.usd.get_context().get_selection().set_selected_prim_paths([joint], True)
    try:
        update_target(None)
        yield
    finally:
        subscription.unsubscribe()
        if viewport.camera_path == camera_path:
            viewport.camera_path = overview_path
        sim.stage.RemovePrim(rig_path)
