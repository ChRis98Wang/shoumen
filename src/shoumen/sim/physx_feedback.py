"""Native PhysX T1 state, torque commands and contact feedback for Isaac Lab."""

from importlib.metadata import version
from operator import index
from typing import NamedTuple
import xml.etree.ElementTree as ET

import torch

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.assets.t1_body import FOOT_LINKS, HIP_KNEE_KD, HIP_KNEE_KP, LEG_JOINTS, STANDING, WHEELS, WHEEL_DAMPING_KD
from shoumen.sim.low_level import CONTROL_HZ, EPISODE_STEPS
from shoumen.sim.randomization import (
    COM_BOUND_M,
    FORCE_BOUND_N,
    GAIN_SCALE,
    GROUND_FRICTION,
    GROUND_RESTITUTION,
    INERTIAL_SCALE,
    PULSE_DURATION_S,
    TORQUE_BOUND_NM,
)


CONTACT_THRESHOLD_N = 0.2
MATERIAL_BUCKETS = 256


class T1PhysxFeedback(NamedTuple):
    q: torch.Tensor
    rpy: torch.Tensor
    toe_positions: torch.Tensor
    base_pose: torch.Tensor
    base_velocity: torch.Tensor


class T1PhysxContacts(NamedTuple):
    loaded: torch.Tensor
    self_contact: torch.Tensor
    nonfoot_ground: torch.Tensor


def make_robot_cfg(base):
    """Enable contact reports and leave torque generation to the explicit controller."""
    cfg = base.copy()
    cfg.spawn.activate_contact_sensors = True
    for actuator in cfg.actuators.values():
        actuator.stiffness = 0.0
        actuator.damping = 0.0
    return cfg


def make_ground_cfg(base):
    """Use the T1 material for contact coefficients on a shared static ground."""
    from isaaclab.sim import RigidBodyMaterialCfg

    cfg = base.copy()
    cfg.spawn.physics_material = RigidBodyMaterialCfg(
        static_friction=0.0,
        dynamic_friction=0.0,
        restitution=0.0,
        friction_combine_mode="max",
        restitution_combine_mode="max",
    )
    return cfg


def prepare_contact_reporting(scene, *, ground_collider="/World/Ground/geometry/mesh"):
    """Enable reports on the actual nested rigid bodies before PhysX resets."""
    from pxr import Sdf, Usd, UsdPhysics

    env_path = Sdf.Path(scene.env_prim_paths[0])
    stage = scene.stage
    robot = stage.GetPrimAtPath(env_path.AppendChild("Robot"))
    rigid_paths = []
    for prim in Usd.PrimRange(robot):
        relative = prim.GetPath().MakeRelativePath(env_path)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid_paths.append(relative)
    if not rigid_paths:
        raise RuntimeError("No rigid bodies found under the source T1 clone")
    ground = stage.GetPrimAtPath(ground_collider)
    if not ground or not ground.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError(f"No PhysX ground collider at {ground_collider}")

    schema = "PhysxContactReportAPI"
    threshold_name = "physxContactReport:threshold"

    def author(spec):
        schemas = spec.GetInfo("apiSchemas")
        if schemas.isExplicit:
            if schema not in schemas.explicitItems:
                schemas.explicitItems = [*schemas.explicitItems, schema]
        elif schema not in schemas.prependedItems:
            schemas.prependedItems = [schema, *schemas.prependedItems]
        spec.SetInfo("apiSchemas", schemas)
        threshold = spec.attributes.get(threshold_name)
        if threshold is None:
            threshold = Sdf.AttributeSpec(spec, threshold_name, Sdf.ValueTypeNames.Float)
        threshold.default = 0.0

    # PhysX clones normally reference one imported URDF layer. Author on that
    # layer's shared specs in memory so new opinions reach every clone in one pass.
    last = Sdf.Path(scene.env_prim_paths[-1])
    shared = []
    for relative in rigid_paths:
        source = stage.GetPrimAtPath(env_path.AppendPath(relative))
        replica = stage.GetPrimAtPath(last.AppendPath(relative))
        if schema in source.GetAppliedSchemas() and schema in replica.GetAppliedSchemas():
            continue
        replica_specs = {(spec.layer.identifier, spec.path) for spec in replica.GetPrimStack()}
        specs = [
            spec for spec in source.GetPrimStack()
            if spec.layer.permissionToEdit and (spec.layer.identifier, spec.path) in replica_specs
        ]
        if specs:
            shared.append(specs[-1])
    with Sdf.ChangeBlock():
        for spec in shared:
            author(spec)

    # Fall back to local opinions if a clone has genuinely independent specs.
    edit = stage.GetEditTarget()
    missing = []
    for path in scene.env_prim_paths:
        env = Sdf.Path(path)
        for relative in rigid_paths:
            prim = stage.GetPrimAtPath(env.AppendPath(relative))
            if schema not in prim.GetAppliedSchemas():
                missing.append(edit.MapToSpecPath(prim.GetPath()))
    with Sdf.ChangeBlock():
        for path in missing:
            author(Sdf.CreatePrimInLayer(edit.GetLayer(), path))
    scene._shoumen_contact_layout = (rigid_paths, ground_collider)


class T1PhysxBody:
    """An adapter for the articulation already initialized by a DirectRLEnv."""

    def __init__(self, env, *, urdf=None, randomize=None):
        from isaaclab.utils.math import euler_xyz_from_quat, quat_apply

        self.num_envs = env.num_envs
        self.device = torch.device(env.device)
        self.robot = env.scene.articulations["robot"]
        self.env_origins = env.scene.env_origins
        self.randomize = env.cfg.randomize if randomize is None else randomize
        self._dt = env.sim.cfg.dt
        self._euler_xyz_from_quat = euler_xyz_from_quat
        self._quat_apply = quat_apply
        self._rng = torch.Generator(device=self.device).manual_seed(env.cfg.seed)
        self._cpu_rng = torch.Generator(device="cpu").manual_seed(env.cfg.seed)
        self._all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._leg_ids, _ = self.robot.find_joints(LEG_JOINTS, preserve_order=True)
        self._effort_ids, _ = self.robot.find_joints(LEG_JOINTS + WHEELS, preserve_order=True)
        self._wheel_ids = self._effort_ids[len(LEG_JOINTS):]
        commands = getattr(self.robot.actuators, "target_command", None)
        self._write_effort = self.robot.set_joint_effort_target_index if commands is None else commands.set_effort_index
        self._effort_keyword = "target" if commands is None else "value"
        self._base_id = self.robot.body_names.index("BASELINK")
        self._toe_ids = [self.robot.body_names.index(foot) for foot in FOOT_LINKS[:2]]
        self._setup_contact_view(env)
        self._body_names = tuple(self.robot.body_names)
        root = ET.parse(urdf if urdf is not None else env.cfg.urdf).getroot()
        joints = {joint.get("name"): joint for joint in root.findall("joint")}
        links = {link.get("name"): link for link in root.findall("link")}
        limits = [joints[name].find("limit") for name in LEG_JOINTS]
        self.lower_limits = self._float([float(limit.get("lower")) for limit in limits])
        self.upper_limits = self._float([float(limit.get("upper")) for limit in limits])
        self._max_effort = self._float([float(limit.get("effort")) for limit in limits])
        self._toe_centers = self._float([
            [float(value) for value in links[name].find("collision/origin").get("xyz").split()]
            for name in FOOT_LINKS[:2]
        ])
        self.stance = self._float(STANDING)
        self._gain = self.stance.new_ones((self.num_envs, 2, len(LEG_JOINTS)))
        self._tick = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._pulse_start = torch.zeros_like(self._tick)
        self._pulse_duration = max(1, round(PULSE_DURATION_S / self._dt))
        self._episode_ticks = max(self._pulse_duration, round(EPISODE_STEPS / (CONTROL_HZ * self._dt)))
        self._pulse = self.stance.new_zeros((self.num_envs, 6))
        if self.randomize:
            self._nominal_mass = self.robot.data.body_mass.torch.clone()
            self._nominal_inertia = self.robot.data.body_inertia.torch.clone()
            self._nominal_com = self.robot.data.body_com_pose_b.torch.clone()
            self._seed_materials()
        self.capture_initial()
        self.versions = dict(
            isaaclab=version("isaaclab"), simulator="PhysX", device=str(self.device), solver="PhysX",
            physics_hz=round(1 / self._dt), control_hz=CONTROL_HZ,
            leg_kp_nm_per_rad=HIP_KNEE_KP, leg_kd_nm_s_per_rad=HIP_KNEE_KD,
            wheel_damping_nm_s_per_rad=WHEEL_DAMPING_KD,
            leg_gain_scale_range=GAIN_SCALE if self.randomize else (1.0, 1.0),
        )

    def _float(self, values):
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    def _setup_contact_view(self, env):
        layout = getattr(env.scene, "_shoumen_contact_layout", None)
        if layout is None:
            raise RuntimeError("Call prepare_contact_reporting(scene) before resetting the training scene")
        rigid_paths, ground = layout
        body_names = [path.name for path in rigid_paths]
        self._foot_sensor_ids = [body_names.index(foot) for foot in FOOT_LINKS]
        self._nonfoot_sensor_ids = [position for position, name in enumerate(body_names) if name not in FOOT_LINKS]
        # Target each nested rigid link and use the one common ground collider.
        prefix = env.scene.env_prim_paths[0].rsplit("_", 1)[0] + "_*"
        bodies = [f"{prefix}/{path}" for path in rigid_paths]
        view = env.sim.physics_manager.get_physics_sim_view()
        self._contact_view = view.create_rigid_contact_view(bodies, filter_patterns=[[ground]] * len(bodies))
        self._contact_bodies = len(bodies)
        if (self._contact_view.sensor_count != self.num_envs * self._contact_bodies
                or self._contact_view.filter_count != 1):
            raise RuntimeError("The PhysX contact view does not match the cloned T1 collision hierarchy")

    def _uniform(self, bounds, shape):
        lower, upper = bounds
        return torch.rand(shape, generator=self._rng, device=self.device) * (upper - lower) + lower

    def _seed_materials(self):
        import warp as wp

        self._materials = wp.to_torch(self.robot.root_view.get_material_properties()).clone()
        friction = torch.empty(MATERIAL_BUCKETS, device="cpu").uniform_(*GROUND_FRICTION, generator=self._cpu_rng)
        restitution = torch.empty(MATERIAL_BUCKETS, device="cpu").uniform_(
            *GROUND_RESTITUTION, generator=self._cpu_rng
        )
        self._material_buckets = torch.stack((friction, friction, restitution), dim=1)

    def capture_initial(self):
        """Capture a nominal pose, for example after the caller settles the robot."""
        self.initial = T1PhysxFeedback(*(value.clone() for value in self.feedback()))
        self._joint_pos = self.robot.data.joint_pos.torch.clone()
        self._joint_vel = self.robot.data.joint_vel.torch.clone()
        self.origin = self.initial.base_pose[:, :3].clone()
        self.origin[:, 2] = self.env_origins[:, 2]
        yaw = self.initial.rpy[:, 2]
        c, s = yaw.cos(), yaw.sin()
        zero, one = torch.zeros_like(yaw), torch.ones_like(yaw)
        self.axes = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), dim=1).reshape(-1, 3, 3)

    def _randomize(self, ids):
        import warp as wp

        rows = len(ids)
        bodies = self.robot.num_bodies
        self._gain[ids] = self._uniform(GAIN_SCALE, (rows, 2, len(LEG_JOINTS)))
        self._pulse_start[ids] = torch.randint(
            self._episode_ticks - self._pulse_duration + 1, (rows,), generator=self._rng, device=self.device
        )
        bounds = self._float((*FORCE_BOUND_N, *TORQUE_BOUND_NM))
        self._pulse[ids] = self._uniform((-1.0, 1.0), (rows, 6)) * bounds
        mass = self._nominal_mass[ids] * self._uniform(INERTIAL_SCALE, (rows, bodies))
        inertia = self._nominal_inertia[ids] * self._uniform(INERTIAL_SCALE, (rows, bodies, 1))
        com = self._nominal_com[ids].clone()
        com[..., :3] += self._uniform((-COM_BOUND_M, COM_BOUND_M), (rows, bodies, 3))
        self.robot.set_masses_index(masses=mass, env_ids=ids)
        self.robot.set_inertias_index(inertias=inertia, env_ids=ids)
        self.robot.set_coms_index(coms=com, env_ids=ids)
        # Use a finite palette across resets to stay under the PhysX material limit.
        cpu_ids = ids.to(device="cpu", dtype=torch.int32)
        buckets = torch.randint(MATERIAL_BUCKETS, (rows,), generator=self._cpu_rng)
        self._materials[cpu_ids.long()] = self._material_buckets[buckets, None, :]
        self.robot.root_view.set_material_properties(
            wp.from_torch(self._materials, dtype=wp.float32), wp.from_torch(cpu_ids, dtype=wp.int32)
        )

    def reset(self, env_ids=None, *, seed=None):
        """Restore captured state and independently sample selected physical worlds."""
        if seed is not None:
            self._rng.manual_seed(seed)
            self._cpu_rng.manual_seed(seed)
        ids = self._all_ids if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        ids = ids.nonzero(as_tuple=True)[0] if ids.dtype == torch.bool else ids.long()
        if not ids.numel():
            return
        self._tick[ids] = 0
        if self.randomize:
            self._randomize(ids)
        self.robot.reset(ids)
        self.robot.write_root_link_pose_to_sim_index(root_pose=self.initial.base_pose[ids], env_ids=ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=self.initial.base_velocity[ids], env_ids=ids)
        self.robot.write_joint_state_to_sim_index(position=self._joint_pos[ids], velocity=self._joint_vel[ids], env_ids=ids)
        self._set_effort(self.stance.new_zeros((len(ids), len(self._effort_ids))), ids)

    def _set_effort(self, effort, env_ids=None):
        self._write_effort(**{self._effort_keyword: effort}, joint_ids=self._effort_ids, env_ids=env_ids)

    def control(self, target):
        """Stage torque-limited leg PD and passive wheel damping for one physics tick."""
        data = self.robot.data
        q = data.joint_pos.torch[:, self._leg_ids]
        qd = data.joint_vel.torch
        delta = target.clamp(self.lower_limits, self.upper_limits) - q
        torque = HIP_KNEE_KP * self._gain[:, 0] * delta - HIP_KNEE_KD * self._gain[:, 1] * qd[:, self._leg_ids]
        torque = torque.clamp(-self._max_effort, self._max_effort)
        wheel_torque = -WHEEL_DAMPING_KD * qd[:, self._wheel_ids]
        self._set_effort(torch.cat((torque, wheel_torque), dim=1))
        if self.randomize:
            active = (self._tick >= self._pulse_start) & (self._tick < self._pulse_start + self._pulse_duration)
            wrench = self._pulse * active[:, None]
            self.robot.instantaneous_wrench_composer.add_forces_and_torques_index(
                forces=wrench[:, None, :3].contiguous(), torques=wrench[:, None, 3:].contiguous(),
                body_ids=[self._base_id], is_global=False,
            )
        self._tick.add_(1)
        return torque

    def feedback(self):
        """Read the real batched articulation in metric world coordinates."""
        data = self.robot.data
        base = data.root_link_pose_w.torch
        toes = data.body_link_pose_w.torch[:, self._toe_ids]
        local_toes = self._toe_centers.expand(self.num_envs, -1, -1).reshape(-1, 3)
        toe_offset = self._quat_apply(toes[..., 3:].reshape(-1, 4), local_toes).reshape(self.num_envs, 2, 3)
        return T1PhysxFeedback(
            data.joint_pos.torch[:, self._leg_ids],
            torch.stack(self._euler_xyz_from_quat(base[:, 3:]), dim=1),
            toes[..., :3] + toe_offset,
            base,
            data.root_com_vel_w.torch,
        )

    def contacts(self):
        """Classify force-bearing ground and same-world link contacts this tick."""
        import warp as wp

        ground_force = wp.to_torch(self._contact_view.get_contact_force_matrix(self._dt))
        ground_force = ground_force.reshape(self._contact_bodies, self.num_envs, 3)
        net_force = wp.to_torch(self._contact_view.get_net_contact_forces(self._dt))
        net_force = net_force.reshape_as(ground_force)
        # The isolated T1 worlds contain only the robot and ground. Removing
        # the ground contribution leaves an estimate from net self-contact forces.
        collision = ((net_force - ground_force).square().sum(dim=-1) > CONTACT_THRESHOLD_N**2).any(dim=0)
        ground = (ground_force.square().sum(dim=-1) > CONTACT_THRESHOLD_N**2).transpose(0, 1)
        return T1PhysxContacts(
            ground[:, self._foot_sensor_ids], collision,
            ground[:, self._nonfoot_sensor_ids].any(dim=1),
        )

    def snapshot_links(self, world_index=None):
        """Copy XYZW link poses and remove the PhysX clone origins for playback."""
        poses = self.robot.data.body_link_pose_w.torch
        if world_index is not None:
            world_index = index(world_index)
            if not 0 <= world_index < self.num_envs:
                raise IndexError(f"World index {world_index} is outside the PhysX batch")
            poses = poses[world_index].clone()
            poses[:, :3] -= self.env_origins[world_index]
        else:
            poses = poses.clone()
            poses[..., :3] -= self.env_origins[:, None]
        return self._body_names, poses.detach().cpu().numpy()
