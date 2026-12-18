"""Optional substep records for the independent native Newton evaluation."""

import numpy as np
import torch

from shoumen.assets.t1_body import LEG_JOINTS
from shoumen.eval_native import lane_map
from shoumen.perception.head_camera import rotation_from_xyzw
from shoumen.timing import CONTROL_HZ, EPISODE_STEPS, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL


class NewtonDiagnostics:
    """Record selected first episodes without per-tick device transfers."""

    def __init__(self, env, count):
        _, _, keep = lane_map(env.core.skill_slices, count, env.num_envs)
        self.lanes = np.flatnonzero(keep)
        self._lanes = torch.as_tensor(self.lanes, device=env.device)
        self._lower = env.body.lower_limits
        self._upper = env.body.upper_limits
        self._dt = env.physics_dt
        self._euler = env.body._euler
        if self._dt != 1 / PHYSICS_HZ:
            raise ValueError(f"Newton diagnostics expect {PHYSICS_HZ} Hz physics samples")
        windows, ticks = EPISODE_STEPS, EPISODE_STEPS * PHYSICS_STEPS_PER_CONTROL
        self._command = self._lower.new_empty((windows, len(self.lanes), 12))
        self._command_ticks = np.empty(windows + 1, dtype=np.int64)
        self._command_ticks[0] = 0
        self._log = {
            name: torch.empty((ticks, len(self.lanes), width), device=env.device, dtype=dtype)
            for name, width, dtype in (
                ("q", 12, torch.float32), ("qd", 12, torch.float32),
                ("limited", 12, torch.bool), ("saturated", 12, torch.bool),
                ("rpy", 3, torch.float32), ("gyro", 3, torch.float32), ("accel", 3, torch.float32),
                ("contacts", 5, torch.bool),
            )
        }
        # Wide transport can change the applied PD reference inside a 20 ms
        # policy window. Preserve q_cmd for older readers and save every tap.
        if hasattr(env.body, "_action_delay_ticks"):
            self._log["q_cmd_pd"] = self._lower.new_empty((ticks, len(self.lanes), 12))
        self._control = -1
        self._tick = 0
        self._previous_velocity = None

    def begin_control(self, raw_target, substeps, body):
        if substeps != PHYSICS_STEPS_PER_CONTROL or self._tick != self._command_ticks[self._control + 1]:
            raise ValueError("Unexpected number of physics samples in a control window")
        self._control += 1
        self._command_ticks[self._control + 1] = self._tick + substeps
        raw = raw_target.index_select(0, self._lanes)
        self._target_limited = (raw < self._lower) | (raw > self._upper)
        if self._previous_velocity is None:
            self._previous_velocity = body.robot.data.root_com_vel_w.torch[self._lanes, :3]

    def command(self, q_cmd, limited, saturated):
        if "q_cmd_pd" in self._log:
            self._log["q_cmd_pd"][self._tick].copy_(q_cmd.index_select(0, self._lanes))
        if self._tick == self._command_ticks[self._control]:
            self._command[self._control].copy_(q_cmd.index_select(0, self._lanes))
        self._log["limited"][self._tick].copy_(limited.index_select(0, self._lanes) | self._target_limited)
        self._log["saturated"][self._tick].copy_(saturated.index_select(0, self._lanes))

    def sample(self, body, contacts):
        # Called after the solve and scene update, before the next PD step or reset.
        data = body.robot.data
        q, qd = body._joint_values()
        quat = data.root_link_pose_w.torch[self._lanes, 3:]
        velocity = data.root_com_vel_w.torch.index_select(0, self._lanes)
        rotation = rotation_from_xyzw(quat)
        gyro = (velocity[:, None, 3:] @ rotation).squeeze(1)
        # Inertial acceleration at the base COM, in base axes. At rest this is
        # zero, as for an accelerometer after gravity compensation.
        accel_world = (velocity[:, :3] - self._previous_velocity) / self._dt
        accel = (accel_world[:, None] @ rotation).squeeze(1)
        self._previous_velocity = velocity[:, :3]
        values = {
            "q": q[self._lanes[:, None], body._backend_legs],
            "qd": qd[self._lanes[:, None], body._backend_legs],
            "rpy": torch.stack(self._euler(quat), dim=1), "gyro": gyro, "accel": accel,
            "contacts": torch.cat((contacts.loaded[self._lanes], contacts.nonfoot_ground[self._lanes, None]), dim=1),
        }
        for name, value in values.items():
            self._log[name][self._tick].copy_(value)
        self._tick += 1

    def finish(self, config, trace):
        if self._control + 1 != EPISODE_STEPS or self._tick != self._command_ticks[-1]:
            raise RuntimeError("Incomplete Newton evaluation substep trace")
        rows = np.searchsorted(config["lane"], self.lanes)
        if not np.array_equal(config["lane"][rows], self.lanes):
            raise ValueError("Diagnostic lanes differ from evaluation lanes")
        windows = trace["length"][rows].copy()
        windows -= trace["simulation_invalid"][rows, windows - 1]
        lengths = self._command_ticks[windows]
        valid = np.arange(lengths.max())[None, :] < lengths[:, None]
        result = {}
        for name, values in self._log.items():
            result[name] = values[:lengths.max()].transpose(0, 1).contiguous().cpu().numpy()
            result[name][~valid] = 0
        if "q_cmd_pd" in result:
            result.update(pd_t=np.arange(lengths.max()) * self._dt,
                          action_delay_ticks=config["action_delay_ticks"][rows],
                          pd_bias_rad=config["pd_bias_rad"][rows],
                          motor_strength=config["motor_strength"][rows])
        commands = self._command[:windows.max()].transpose(0, 1).contiguous().cpu().numpy()
        commands[np.arange(windows.max())[None, :] >= windows[:, None]] = 0
        return dict(result, version=np.asarray(2), lane=self.lanes, cmd_length=windows, length=lengths,
                    control_hz=np.asarray(CONTROL_HZ), physics_hz=np.asarray(PHYSICS_HZ),
                    cmd_t=self._command_ticks[:windows.max()] * self._dt, q_cmd=commands,
                    sample_t=np.arange(1, lengths.max() + 1) * self._dt,
                    active_t=self._command_ticks[config["start"][rows]] * self._dt,
                    target_yaw_rad=config["initial_yaw_rad"][rows],
                    joint_names=np.asarray(LEG_JOINTS), joint_lower_rad=self._lower.cpu().numpy(),
                    joint_upper_rad=self._upper.cpu().numpy(), imu_kind=np.asarray("sim_truth"),
                    gyro_frame=np.asarray("body"), accel_frame=np.asarray("body"), gravity_removed=np.asarray(True),
                    accel_source=np.asarray("Newton base COM world velocity difference rotated into base axes"),
                    command_source=np.asarray("First PD target per control window in q_cmd, every applied target in q_cmd_pd"
                                              if "q_cmd_pd" in result else
                                              "Filtered and clamped joint reference used by Newton leg PD"),
                    limited_source=np.asarray("Joint-angle clamp at policy target or final PD reference"),
                    saturation_source=np.asarray("Clip of commanded PD effort against URDF effort bound"),
                    contact_source=np.asarray("Newton rigid contact force magnitude exceeding 0.2 N"))
