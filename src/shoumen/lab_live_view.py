"""Mirror a training snapshot into an inspectable Isaac Lab PhysX articulation."""

import math
from pathlib import Path
from time import monotonic
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.crowd_view import CROWD_PATH, CrowdCamera
from shoumen.kit_view import PoseStream, _apply_camera_command, _apply_training_command, _atomic_text, _log


class _JointPoseMap:
    """Recover the URDF joint coordinates from Newton's world-frame link poses."""

    def __init__(self, urdf, joint_names, link_names):
        links = {name: index for index, name in enumerate(link_names)}
        joints = {joint.get("name"): joint for joint in ET.parse(urdf).getroot().findall("joint")}
        self.base = links["BASELINK"]
        self.parents, self.children = [], []
        self.continuous, self.midpoints = [], []
        axes, origins = [], []
        for name in joint_names:
            joint = joints.get(name)
            if joint is None or joint.get("type") not in ("revolute", "continuous"):
                raise ValueError(f"Cannot map PhysX joint {name!r} to a rotating joint in {urdf}")
            self.parents.append(links[joint.find("parent").get("link")])
            self.children.append(links[joint.find("child").get("link")])
            axis = joint.find("axis")
            axis_xyz = np.fromstring(axis.get("xyz", "1 0 0") if axis is not None else "1 0 0", sep=" ")
            axes.append(axis_xyz / np.linalg.norm(axis_xyz))
            origin = joint.find("origin")
            origins.append(np.fromstring(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" "))
            limit = joint.find("limit")
            lower = float(limit.get("lower", "-inf")) if limit is not None else -math.inf
            upper = float(limit.get("upper", "inf")) if limit is not None else math.inf
            free = joint.get("type") == "continuous" or upper - lower >= math.tau
            self.continuous.append(free)
            self.midpoints.append(0.0 if free else 0.5 * (lower + upper))
        self.axes = np.asarray(axes)
        self.origin_inverse = Rotation.from_euler("xyz", origins).inv()
        self.continuous = np.asarray(self.continuous)
        self.midpoints = np.asarray(self.midpoints)

    def decode(self, poses, previous=None):
        rotation = Rotation.from_quat(poses[:, 3:])
        motion = self.origin_inverse * rotation[self.parents].inv() * rotation[self.children]
        quaternion = motion.as_quat()
        signed_sine = np.einsum("ij,ij->i", quaternion[:, :3], self.axes)
        principal = 2 * np.arctan2(signed_sine, quaternion[:, 3])
        reference = self.midpoints if previous is None else np.where(self.continuous, previous, self.midpoints)
        return principal + math.tau * np.rint((reference - principal) / math.tau)


class _InspectCamera(CrowdCamera):
    """Follow the selected world even when its proxy is replaced by PhysX."""

    valid = None

    def update(self, *, force=False):
        from pxr import Gf

        if self.world_index is None or (not force and self.viewport.camera_path != self.follow_path):
            return
        if self.valid is not None and not self.valid[self.world_index]:
            return
        instance = self.world_index * self.body_count + self.base_index
        position = tuple(self.positions.Get()[instance])
        if position != self.last_position:
            self.position.Set(Gf.Vec3d(*position))
            self.last_position = position


class _ArticulationMirror:
    def __init__(self, env, stage, urdf, source):
        import omni.physx
        from pxr import Sdf, UsdGeom
        import torch

        self.robot = env.scene.articulations["robot"]
        if self.robot.num_instances != 1:
            raise ValueError("The live inspector requires one native T1 articulation")
        self.prim_path = self.robot.root_view.prim_paths[0]
        root = Sdf.Path(self.prim_path)
        robot_name = self.robot.cfg.prim_path.rsplit("/", 1)[-1]
        prim = next((path for path in reversed(root.GetPrefixes()) if path.name == robot_name), root)
        self.visible = UsdGeom.Imageable(stage.GetPrimAtPath(prim))
        self.joint_names = tuple(self.robot.joint_names)
        self.joints = _JointPoseMap(urdf, self.joint_names, source._link_names)
        self.zero_joint_velocity = torch.zeros((1, len(self.joint_names)), device=self.robot.device)
        self.zero_root_velocity = torch.zeros((1, 6), device=self.robot.device)
        self.physics = omni.physx.get_physx_interface()
        self.view = env.sim.physics_manager.get_physics_sim_view()
        self.source = source
        self.selected = None
        self.angles = None
        self.position = None
        self.joint_positions = None

    def apply(self, index):
        from pxr import Vt
        import torch

        poses, valid = self.source._crowd_latest
        writer = self.source._crowd_poses
        invalid = np.empty(0, dtype=np.int64) if valid is None else np.flatnonzero(~valid)
        if valid is None or valid[index]:
            pose = poses[index]
            root = pose[self.joints.base].copy()
            root[:3] += writer.offsets[index, 0]
            angles = self.joints.decode(pose, self.angles if index == self.selected else None)
            root_tensor = torch.as_tensor(root[None], dtype=torch.float32, device=self.robot.device)
            angles_tensor = torch.as_tensor(angles[None], dtype=torch.float32, device=self.robot.device)
            self.robot.write_root_link_pose_to_sim_index(root_pose=root_tensor)
            self.robot.write_root_velocity_to_sim_index(root_velocity=self.zero_root_velocity)
            self.robot.write_joint_state_to_sim_index(position=angles_tensor, velocity=self.zero_joint_velocity)
            # PhysX's non-Fabric inspector needs explicit kinematics and USD synchronization.
            self.view.update_articulations_kinematic()
            self.physics.update_transformations(False, True)
            self.visible.MakeVisible()
            self.position = self.robot.data.root_link_pose_w.torch[0, :3].detach().cpu().tolist()
            self.joint_positions = self.robot.data.joint_pos.torch[0].detach().cpu().tolist()
            self.angles = angles
            self.selected = index
            invalid = np.append(invalid, index)
        else:
            self.visible.MakeInvisible()
            self.position = None
            self.joint_positions = None
            self.angles = None
            self.selected = index
        body_count = len(writer.names)
        hidden_ids = (invalid[:, None] * body_count + np.arange(body_count)).ravel()
        writer.invisible_ids_attr.Set(Vt.Int64Array.FromNumpy(hidden_ids))


def run_live(env, app, *, stream: Path, control: Path, crowd_stage: Path,
             follow: int | None, overview: bool, smoke_steps: int = 0):
    """Display a read-only training stream inside the registered native inspector."""
    import omni.timeline
    import omni.usd
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, UsdGeom

    task = env.unwrapped
    context = omni.usd.get_context()
    stage = context.get_stage()
    viewport = get_active_viewport()
    if stage is None or viewport is None:
        raise RuntimeError("The Isaac Lab inspector requires an active USD stage and viewport")
    session = stage.GetSessionLayer()
    previous_target = stage.GetEditTarget()
    previous_player = task.sim.get_setting("/app/player/playSimulations")
    try:
        task.sim.set_setting("/app/player/playSimulations", False)
        stage.SetEditTarget(session)
        # Keep the collision ground and position the wide field just below its surface.
        field = stage.GetPrimAtPath("/World/Field")
        if field:
            UsdGeom.Xformable(field).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.015))
        sky = stage.GetPrimAtPath("/World/Sky")
        if sky:
            sky.SetActive(False)
        if not stage.GetPrimAtPath(CROWD_PATH):
            raise RuntimeError(f"No crowd instancer was loaded from {crowd_stage}")
        source = PoseStream(stage, stream, crowd=True)
        sample = source.read()
        if sample is None:
            raise RuntimeError(f"No initial training snapshot is available at {stream}")
        camera = _InspectCamera(stage, viewport)
        camera.valid = source._crowd_latest[1]
        camera.follow(follow)
        if overview:
            camera.overview()
        mirror = _ArticulationMirror(task, stage, Path(getattr(task.cfg, "urdf", DEFAULT_URDF)), source)
        mirror.apply(camera.world_index)
        frames = 1
        fields = dict(world_count=sample["world_count"], native_articulation=str(mirror.prim_path),
                      selected_world=camera.world_index, native_joints=list(mirror.joint_names),
                      joint_count=len(mirror.joint_names), native_root_position_m=mirror.position,
                      native_joint_positions_rad=mirror.joint_positions)
        _log("lab_live_ready", frame=sample["frame"], **fields, **camera.status())

        timeline = omni.timeline.get_timeline_interface()
        timeline.set_looping(True)
        timeline.play()
        playback_token = camera_token = current_control = None
        deadline = monotonic() + 30
        while app.is_running() and (not smoke_steps or frames < smoke_steps):
            app.update()
            playback_token, playback_changed = _apply_training_command(
                control.with_name("command.txt"), timeline, playback_token
            )
            if playback_changed:
                app.update()
            camera_token = _apply_camera_command(control.with_name("camera_command.txt"), camera, camera_token)
            mode = "play" if timeline.is_playing() else "pause"
            if mode != current_control:
                _atomic_text(control, mode + "\n")
                current_control = mode
            frame = source.read() if mode == "play" else None
            if frame is not None or camera.world_index != mirror.selected:
                camera.valid = source._crowd_latest[1]
                camera.update()
                mirror.apply(camera.world_index)
                fields.update(selected_world=camera.world_index, native_root_position_m=mirror.position,
                              native_joint_positions_rad=mirror.joint_positions)
                if frame is not None:
                    frames += 1
                    if smoke_steps:
                        _log("lab_live_frame", frame=frame["frame"], **fields)
            if smoke_steps and monotonic() >= deadline:
                raise TimeoutError(f"The native live inspector received {frames} of {smoke_steps} requested frames")
        return {**fields, "received_frames": frames}
    finally:
        _atomic_text(control, "stop\n")
        stage.SetEditTarget(previous_target)
        task.sim.set_setting("/app/player/playSimulations", previous_player)
