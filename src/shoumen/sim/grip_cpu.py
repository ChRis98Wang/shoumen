"""Use the midpoint task with the existing single-world CPU Newton backend."""

import numpy as np
import torch
import warp as wp

from shoumen.learning.bezier_reward import BezierReward
from shoumen.learning.grip_v2 import GripRewardV2, score_window
from shoumen.sim.drive_window import DriveWindow
from shoumen.sim.gpu_physics import T1GPUFeedback, T1GPUStep
from shoumen.sim.keeper_grip import grip_controller_mode, make_grip_env
from shoumen.sim.low_level import LowLevelEnv, _ControlWindow
from shoumen.sim.newton_feedback import _contact_bits


def _batch(value, *, dtype=torch.float32):
    return torch.as_tensor(value, dtype=dtype).unsqueeze(0)


class _ScalarPhysics:
    """Make the scalar PD loop expose the same feedback as native batched training."""

    def __init__(self, world):
        self.world = world
        self.stance = torch.as_tensor(world.stance, dtype=torch.float32)
        self.lower_limits = torch.as_tensor(world.robot.lower_limits, dtype=torch.float32)
        self.upper_limits = torch.as_tensor(world.robot.upper_limits, dtype=torch.float32)
        self.origin, self.axes = _batch(world.origin), _batch(world.axes)
        self.initial = self._feedback(world.initial)
        self.versions = world.versions
        self.drive_window = None
        # Use the same friction anchors, COM and load threshold as the batched
        # Newton path. The scalar world has one plane and one T1 articulation.
        model = world.manager.get_model()
        ground = np.zeros(model.shape_count, dtype=bool)
        ground[world.ground] = True
        support = np.full(model.body_count, 16, dtype=np.int32)
        for link, bit in world.foot_ids.items():
            support[link] = 1 << bit
        self._ground = wp.array(ground, dtype=wp.bool, device="cpu")
        self._support = wp.array(support, dtype=wp.int32, device="cpu")
        self._lanes = wp.zeros(model.body_count, dtype=wp.int32, device="cpu")
        self._bits = wp.zeros(1, dtype=wp.int32, device="cpu")
        self._slip = wp.zeros(1, dtype=wp.float32, device="cpu")

    def _contact_slip(self):
        manager = self.world.manager
        c, model, state = manager.get_contacts(), manager.get_model(), manager.get_state_0()
        self._slip.zero_()
        self._bits.zero_()
        count = int(c.rigid_contact_count.numpy()[0])
        if count > c.rigid_contact_max:
            raise RuntimeError("Newton CPU rigid contact buffer overflow")
        if count:
            wp.launch(
                _contact_bits, count,
                inputs=[c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
                        c.force, model.shape_body, self._ground, self._lanes, self._support, self._bits,
                        c.rigid_contact_point0, c.rigid_contact_point1, c.rigid_contact_offset0,
                        c.rigid_contact_offset1, c.rigid_contact_normal, state.body_q, state.body_qd,
                        model.body_com, self._slip],
                device="cpu",
            )
        return wp.to_torch(self._slip)

    def _feedback(self, data):
        velocity = self.world.robot.base_vel(self.world.manager)
        return T1GPUFeedback(*map(_batch, (data.q, data.rpy, data.toe_positions, data.base_pose, velocity)))

    def reset(self, *, seed=None):
        self.world.reset(seed=seed)
        self.drive_window = None

    def step(self, target, substeps):
        world = self.world
        world.filtered = target[0].numpy().astype(float)
        window = _ControlWindow(world.filtered, "physics", world.rest_points, 0.0, substeps)
        robot = world.robot
        self.drive_window = DriveWindow(torch.as_tensor(robot.leg_effort_limits),
                                        torch.as_tensor(robot.leg_velocity_limits), 1, substeps,
                                        streaks=self.drive_window.streaks if self.drive_window is not None else None)
        for _ in range(substeps):
            world.apply_control(window)
            dq = world.manager.get_state_0().joint_qd.numpy()[robot.leg_qd]
            self.drive_window.command(torch.from_numpy(window.torque[None]), torch.from_numpy(dq[None]))
            world.sim.step(render=False)
            world.observe_physics_tick(window)
            self.drive_window.contact(_batch(window.loaded, dtype=torch.bool))
            self.drive_window.slip(self._contact_slip())
        feedback = self._feedback(world.robot.feedback(world.manager))
        return T1GPUStep(feedback, _batch(window.torque), _batch(window.loaded, dtype=torch.bool),
                         torch.tensor([window.collision]), torch.tensor([window.airborne]))


class GripSkillEnv:
    """Independent CPU evaluation and single-world playback of a grip checkpoint."""

    def __init__(self, skill, *, seed, randomize, urdf, imitation_mode, sample_gap_commands=True, prepared=False):
        self.prepared = prepared
        self.imitation_mode = imitation_mode
        controller = grip_controller_mode(imitation_mode, prepared=prepared)
        self.core = LowLevelEnv(skill, seed, randomize, urdf, imitation_mode=controller)
        self._sample_gap_commands = sample_gap_commands
        self._seed = seed

    def __enter__(self):
        with self.core:
            self.physics = _ScalarPhysics(self.core)
            self.task = make_grip_env(
                1, skills=(self.core.skill,), seed=self._seed, randomize=self.core.randomize, device="cpu",
                physics=self.physics, imitation_mode=self.imitation_mode, prepared=self.prepared,
                sample_gap_commands=self._sample_gap_commands,
            )
            self._reward = (GripRewardV2 if self.prepared else BezierReward)(1, "cpu")
            self._stack = self.core.stack.pop_all()
        return self

    def __exit__(self, *args):
        return self._stack.__exit__(*args)

    @property
    def versions(self):
        return self.physics.versions

    @property
    def episode_parameters(self):
        return {
            **self.core.episode_parameters, "side": self.core.side,
            "wait_control_steps": self.task._start.item(),
            "curve_points_m": self.task._points[0].tolist(),
            "pair_gap_command_m": self.task._gap_command.item(),
        }

    def reset(self, side=None, *, seed=None):
        observation = self.task.reset(side=side, seed=seed)
        self.core.side = self.task._side.item()
        self._reward.reset()
        self._done = False
        return observation[0].numpy().copy()

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping a new episode")
        control = self.task.begin_control(_batch(action))
        _, terminated, truncated, data = self.task.finish_control(
            control, self.physics.step(control.filtered, control.substeps),
        )
        done = terminated | truncated
        reward, terms = score_window(self._reward, data, self.task.skill_ids, terminated, truncated,
                                     data["simulation_invalid"])
        data.update(terms)
        observation = data["final_observation"][0].numpy().copy()
        fields = {k: v.item() if v.numel() == 1 else v[0].numpy().copy()
                  for k, v in data.items() if k != "final_observation"}
        fields["pair_gap_command_m"] = self.task._gap_command.item()
        fields["stage"] = ("wait", "skill", "recover")[fields["stage"]]
        fields["failure"] = (None, "fall", "self_contact", "tracking_error", "simulation_invalid")[fields["failure"]]
        self._done = done.item()
        return observation, reward.item(), terminated.item(), truncated.item(), fields
