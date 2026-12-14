"""A live ball and goal in the official Newton T1 scene."""

import numpy as np
import torch
import warp as wp

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.sim import PreviewSurfaceCfg
from isaaclab.utils.configclass import configclass
from isaaclab_newton.physics import NewtonCfg
from isaaclab_visualizers.kit import KitVisualizerCfg

from shoumen.assets.t1_body import FOOT_LINKS
from shoumen.soccer.pitch import build_pitch_configs, set_ball_inertia
from shoumen.soccer.shooting import BALL, GoalLine

from ..goalkeeper_env import GoalkeeperManagerEnv
from ..goalkeeper_env_cfg import GoalkeeperNewtonEnvCfg, GoalkeeperNewtonSceneCfg
from ..mdp.actions import LegAction, LegActionCfg


_PARKED = (4.0, 2.0, BALL.radius)


def _spawn_ball(prim_path, cfg, *args, **kwargs):
    from isaaclab.sim.spawners.shapes import spawn_sphere

    prim = spawn_sphere(prim_path, cfg, *args, **kwargs)
    set_ball_inertia(prim.GetStage(), prim.GetPath())
    return prim


_fixtures, _ball = build_pitch_configs(env_prim="{ENV_REGEX_NS}", ball_position=_PARKED)
_ground, _right_post, _left_post, _crossbar = _fixtures
_ground.prim_path = "{ENV_REGEX_NS}/Ground"
_ground.collision_group = 0
_ground.spawn.visual_material = PreviewSurfaceCfg(diffuse_color=(0.13, 0.32, 0.16))
for _fixture in (_right_post, _left_post, _crossbar):
    _fixture.collision_group = 0
    _fixture.spawn.visual_material = PreviewSurfaceCfg(diffuse_color=(0.88, 0.9, 0.92))
_ball.spawn.func = _spawn_ball


@configclass
class PlannerPitchSceneCfg(GoalkeeperNewtonSceneCfg):
    """Each Newton world has an isolated pitch, goalkeeper and rigid ball."""

    ground: AssetBaseCfg = _ground
    right_post: AssetBaseCfg = _right_post
    left_post: AssetBaseCfg = _left_post
    crossbar: AssetBaseCfg = _crossbar
    ball: RigidObjectCfg = _ball


class PitchLegAction(LegAction):
    """Use skill actions normally and accept absolute joint targets for pitch replay."""

    absolute_targets = False

    @property
    def processed_actions(self):
        if self.absolute_targets:
            return self._raw
        return super().processed_actions

    def process_actions(self, actions):
        if not self.absolute_targets:
            super().process_actions(actions)
            return
        self._raw.copy_(actions)
        self._tick = 0

    def apply_actions(self):
        if not self.absolute_targets:
            super().apply_actions()
            return
        if self._tick:
            self._env.on_physics_tick()
        self._torque = self._env.body.control(self._raw)
        self._tick += 1

    def finish_replay(self):
        # The final solver tick has no subsequent apply_actions callback.
        self._env.on_physics_tick()
        return self._torque


@configclass
class PitchActionsCfg:
    legs: LegActionCfg = LegActionCfg(class_type=PitchLegAction, asset_name="robot")


@configclass
class PlannerPitchEnvCfg(GoalkeeperNewtonEnvCfg):
    """Use the native T1 physics and control settings for the full pitch."""

    scene: PlannerPitchSceneCfg = PlannerPitchSceneCfg(num_envs=1, env_spacing=32.0, replicate_physics=True)
    actions: PitchActionsCfg = PitchActionsCfg()
    randomize: bool = False


@wp.kernel(enable_backward=False)
def _ball_contact_bits(
    count: wp.array[int], shape0: wp.array[int], shape1: wp.array[int],
    force: wp.array[wp.spatial_vector], ball_lane: wp.array[int], shape_kind: wp.array[int],
    output: wp.array[int],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a = shape0[i]
    b = shape1[i]
    if a < 0 or b < 0:
        return
    lane = ball_lane[a]
    other = b
    if lane < 0:
        lane = ball_lane[b]
        other = a
    if lane < 0:
        return
    linear_force = wp.spatial_top(force[i])
    if wp.dot(linear_force, linear_force) > 0.0:
        wp.atomic_or(output, lane, shape_kind[other])


class PlannerPitchEnv(GoalkeeperManagerEnv):
    """Advance T1 and record ball events from the same 1 kHz solver.

    Positions are in each pitch's frame with +X toward the shooter and +Z up.
    The goal plane is X=0. Event ticks are counted from the last ball launch.
    """

    default_cfg_type = PlannerPitchEnvCfg
    cfg: PlannerPitchEnvCfg

    def _configure_backend(self, cfg):
        if not isinstance(cfg.sim.physics, NewtonCfg):
            raise ValueError("The goalkeeper pitch requires Newton")
        ground_size = cfg.scene.ground.spawn.size
        super()._configure_backend(cfg)
        cfg.scene.ground.spawn.size = ground_size
        if cfg.scene.num_envs == 1 and cfg.sim.default_visualizer_cfg is None:
            cfg.sim.default_visualizer_cfg = KitVisualizerCfg(eye=(4.4, 2.9, 2.5), lookat=(1.7, 0.0, 0.3))

    def _initialize_runtime(self):
        super()._initialize_runtime()
        self.ball = self.scene.rigid_objects["ball"]
        self._goal_line = GoalLine(self.num_envs, self.device)
        self._active_ball = torch.zeros_like(self._goal_line.scored)
        self._launch_ticks = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.goal_tick = torch.zeros_like(self._launch_ticks)
        self.robot_touch_tick = torch.zeros_like(self._launch_ticks)
        self.frame_touch_tick = torch.zeros_like(self._launch_ticks)
        self.ground_touch_tick = torch.zeros_like(self._launch_ticks)
        self.front_ball_contact = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.bool)
        self.front_ball_touch_tick = torch.zeros_like(self.front_ball_contact, dtype=torch.long)
        self.bilateral_contact_ticks = torch.zeros_like(self._launch_ticks)
        self.max_bilateral_contact_ticks = torch.zeros_like(self._launch_ticks)
        self._front_contact_bits = torch.tensor((8, 16), device=self.device, dtype=torch.int32)
        self._configure_ball_contacts()
        self._previous_ball = self.ball_position

    def _configure_ball_contacts(self):
        model = self.body.model
        body_world = model.body_world.numpy()
        ball_ids = np.flatnonzero([label.endswith("/Ball") for label in model.body_label])
        worlds = body_world[ball_ids]
        if sorted(worlds.tolist()) != list(range(self.num_envs)):
            raise RuntimeError("Expected one Newton ball per cloned pitch")
        self._ball_ids = torch.as_tensor(ball_ids[np.argsort(worlds)], device=self.device)
        owner = model.shape_body.numpy()
        ball_lane = np.full(model.body_count, -1, dtype=np.int32)
        ball_lane[ball_ids] = worlds
        lane = np.full(model.shape_count, -1, dtype=np.int32)
        attached = owner >= 0
        lane[attached] = ball_lane[owner[attached]]
        body_kind = np.asarray([int("Robot" in label.split("/")) for label in model.body_label], dtype=np.int32)
        for bit, name in zip((8, 16), FOOT_LINKS[:2], strict=True):
            on_foot = np.asarray([label.endswith(f"/{name}") for label in model.body_label])
            if on_foot.sum() != self.num_envs:
                raise RuntimeError(f"Expected one Newton {name} per world")
            body_kind[on_foot] |= bit
        shape_kind = np.zeros(model.shape_count, dtype=np.int32)
        shape_kind[attached] = body_kind[owner[attached]]
        for i, label in enumerate(model.shape_label):
            path = label.split("/")
            if any(name in path for name in ("RightPost", "LeftPost", "Crossbar")):
                shape_kind[i] = 2
            elif "Ground" in path:
                shape_kind[i] = 4
        if not {0, 1, 2, 4, 9, 17}.issubset(shape_kind):
            raise RuntimeError("Expected Newton collision shapes for the robot, goal frame, ground and ball")
        self._ball_lane = wp.array(lane, dtype=wp.int32, device=model.device)
        self._shape_kind = wp.array(shape_kind, dtype=wp.int32, device=model.device)
        self._ball_contact_bits = wp.zeros(self.num_envs, dtype=wp.int32, device=model.device)
        self._ball_contacts = wp.to_torch(self._ball_contact_bits)

    @property
    def ball_position(self) -> torch.Tensor:
        """Live Newton centre positions in pitch-local coordinates, in metres."""
        state = self.sim.physics_manager.get_state_0()
        return wp.to_torch(state.body_q)[self._ball_ids, :3] - self.scene.env_origins

    @property
    def ball_velocity(self) -> torch.Tensor:
        """Live linear velocities in m/s along the pitch axes."""
        state = self.sim.physics_manager.get_state_0()
        return wp.to_torch(state.body_qd)[self._ball_ids, :3]

    @property
    def ball_angular_velocity(self) -> torch.Tensor:
        """Live angular velocities in rad/s along the pitch axes."""
        state = self.sim.physics_manager.get_state_0()
        return wp.to_torch(state.body_qd)[self._ball_ids, 3:]

    @property
    def front_foot_positions(self) -> torch.Tensor:
        """Actual FL and FR toe collision centres in pitch coordinates."""
        return self.body.feedback().toe_positions - self.scene.env_origins[:, None]

    @property
    def front_foot_distance(self) -> torch.Tensor:
        """Euclidean separation in 3D between the two front feet, in metres."""
        feet = self.front_foot_positions
        return torch.linalg.vector_norm(feet[:, 0] - feet[:, 1], dim=1)

    @property
    def scored(self) -> torch.Tensor:
        return self.goal_tick > 0

    @property
    def robot_touched(self) -> torch.Tensor:
        return self.robot_touch_tick > 0

    def reset_commands(self, env_ids):
        super().reset_commands(env_ids)
        self._reset_ball_for_episode(env_ids)

    def _reset_ball_for_episode(self, env_ids):
        self.reset_ball(env_ids)

    @torch.no_grad()
    def reset_ball(self, mask, position=None, velocity=None, angular_velocity=None):
        """Relaunch selected balls, or park them outside play when no pose is given.

        Pass a boolean lane mask or selected indices. Vectors may be a 3-vector,
        one row per selected lane, or the complete batch in lane order.
        """
        ids = torch.as_tensor(mask, device=self.device)
        if ids.dtype == torch.bool:
            if ids.shape != (self.num_envs,):
                raise ValueError("Expected a [num_envs] ball reset mask")
            ids = ids.nonzero(as_tuple=True)[0]
        elif ids.ndim != 1 or (ids.numel() and ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Expected a 1D sequence of ball reset indices")
        ids = ids.to(torch.long)
        if not ids.numel():
            return
        if position is None and (velocity is not None or angular_velocity is not None):
            raise ValueError("A ball launch velocity requires a launch position")

        def select(vec, default):
            rows = torch.as_tensor(default if vec is None else vec, device=self.device, dtype=torch.float32)
            if rows.shape == (3,):
                return rows.expand(len(ids), -1)
            if rows.shape == (self.num_envs, 3):
                return rows[ids]
            if rows.shape == (len(ids), 3):
                return rows
            raise ValueError("Ball state vectors must have shape [3], [num_envs, 3] or [selected, 3]")

        xyz = select(position, _PARKED) + self.scene.env_origins[ids]
        quat = xyz.new_tensor((0, 0, 0, 1)).expand(len(ids), -1)
        linear = select(velocity, (0.0, 0.0, 0.0))
        angular = select(angular_velocity, (0.0, 0.0, 0.0))
        torch._assert_async(torch.isfinite(xyz).all() & torch.isfinite(linear).all() & torch.isfinite(angular).all(),
                            "Ball launch position, velocity and spin must be finite")
        self.ball.reset(ids)
        self.ball.write_root_pose_to_sim_index(root_pose=torch.cat((xyz, quat), dim=1), env_ids=ids)
        self.ball.write_root_velocity_to_sim_index(root_velocity=torch.cat((linear, angular), dim=1), env_ids=ids)
        self.sim.forward()
        self._previous_ball[ids] = xyz - self.scene.env_origins[ids]
        self._active_ball[ids] = position is not None
        self._launch_ticks[ids] = 0
        self._goal_line.reset(ids)
        self.goal_tick[ids] = self.robot_touch_tick[ids] = self.frame_touch_tick[ids] = self.ground_touch_tick[ids] = 0
        self.front_ball_contact[ids] = False
        self.front_ball_touch_tick[ids] = 0
        self.bilateral_contact_ticks[ids] = self.max_bilateral_contact_ticks[ids] = 0

    def _record_pitch_tick(self):
        current = self.ball_position
        scored = self._goal_line.step(self._previous_ball, current)
        self._previous_ball.copy_(current)
        self._launch_ticks += self._active_ball
        self._latch_tick(self.goal_tick, scored)

        contacts = self.sim.physics_manager.get_contacts()
        self._ball_contact_bits.zero_()
        wp.launch(
            _ball_contact_bits, contacts.rigid_contact_max,
            inputs=[contacts.rigid_contact_count, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                    contacts.force, self._ball_lane, self._shape_kind, self._ball_contact_bits],
            device=self.body.model.device,
        )
        torch._assert_async(wp.to_torch(contacts.rigid_contact_count)[0] <= contacts.rigid_contact_max,
                            "Official Newton rigid contact buffer overflow")
        self._latch_tick(self.robot_touch_tick, (self._ball_contacts & 1) != 0)
        self._latch_tick(self.frame_touch_tick, (self._ball_contacts & 2) != 0)
        self._latch_tick(self.ground_touch_tick, (self._ball_contacts & 4) != 0)
        # Every collider owned by the FL/FR foot bodies contributes, including
        # a future foot asset with multiple collider pieces on either body.
        feet = (self._ball_contacts[:, None] & self._front_contact_bits) != 0
        self.front_ball_contact.copy_(feet & self._active_ball[:, None])
        torch.where(self.front_ball_contact & (self.front_ball_touch_tick == 0),
                    self._launch_ticks[:, None], self.front_ball_touch_tick, out=self.front_ball_touch_tick)
        both = self.front_ball_contact.all(dim=1)
        self.bilateral_contact_ticks.add_(1).mul_(both)
        torch.maximum(self.max_bilateral_contact_ticks, self.bilateral_contact_ticks, out=self.max_bilateral_contact_ticks)

    def _latch_tick(self, destination, event):
        torch.where(self._active_ball & event & (destination == 0), self._launch_ticks, destination, out=destination)

    def on_physics_tick(self):
        self._record_pitch_tick()

    def augment_info(self, info):
        super().augment_info(info)
        info.update(scored=self.scored, robot_touched=self.robot_touched, goal_tick=self.goal_tick.clone(),
                    robot_touch_tick=self.robot_touch_tick.clone(), frame_touch_tick=self.frame_touch_tick.clone())

    @torch.no_grad()
    def step_physics(self, target, ticks=1):
        """Replay absolute targets for exactly the requested solver ticks."""
        if target.shape != (self.num_envs, self.core.action_dim) or not isinstance(ticks, int) or ticks < 1:
            raise ValueError("Expected [num_envs, 12] joint targets and at least one physics tick")
        action = self.action_manager.get_term("legs")
        decimation = self.cfg.decimation
        self.cfg.decimation = ticks
        action.absolute_targets = True
        try:
            ManagerBasedEnv.step(self, target)
            return action.finish_replay()
        finally:
            action.absolute_targets = False
            self.cfg.decimation = decimation
