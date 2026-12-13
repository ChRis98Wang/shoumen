"""Interactive T1 articulation preview backed by Isaac Lab PhysX."""

from pathlib import Path

import torch

from isaaclab.envs import DirectRLEnv

from shoumen.assets.t1_body import LEG_JOINTS, WHEELS

from .inspect_cfg import GoalkeeperInspectEnvCfg


class GoalkeeperInspectEnv(DirectRLEnv):
    cfg: GoalkeeperInspectEnvCfg

    def _setup_scene(self):
        # Compose visual-only neighbors before PhysX acquires its tensor handles.
        if self.cfg.crowd_stage:
            self.sim.stage.GetRootLayer().subLayerPaths.append(self.cfg.crowd_stage)

    def __init__(self, cfg: GoalkeeperInspectEnvCfg | None = None, render_mode: str | None = None, **kwargs):
        cfg = cfg.copy() if cfg is not None else GoalkeeperInspectEnvCfg()
        urdf = Path(cfg.urdf).expanduser().resolve(strict=True)
        cfg.scene.robot.spawn.asset_path = str(urdf)
        super().__init__(cfg, render_mode, **kwargs)

        self.robot = self.scene.articulations["robot"]
        self._joint_ids, _ = self.robot.find_joints(LEG_JOINTS + WHEELS, preserve_order=True)
        self._leg_ids = self._joint_ids[:len(LEG_JOINTS)]
        self._standing = self.robot.data.default_joint_pos.torch[:, self._leg_ids]
        limits = self.robot.data.soft_joint_pos_limits.torch[:, self._leg_ids]
        self._lower_limits, self._upper_limits = limits.unbind(dim=-1)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        offsets = self.cfg.action_scale * actions.clamp(-1.0, 1.0)
        self._targets = (self._standing + offsets).clamp(self._lower_limits, self._upper_limits)

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target_index(target=self._targets, joint_ids=self._leg_ids)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        position = self.robot.data.joint_pos.torch[:, self._joint_ids]
        velocity = self.robot.data.joint_vel.torch[:, self._joint_ids]
        return {"policy": torch.cat((position, velocity), dim=-1)}

    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length
        return torch.zeros_like(time_out), time_out

    def _reset_idx(self, env_ids) -> None:
        super()._reset_idx(env_ids)
        root_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] += self.scene.env_origins[env_ids]
        root_velocity = self.robot.data.default_root_vel.torch[env_ids]
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids]
        joint_vel = self.robot.data.default_joint_vel.torch[env_ids]
        self.robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
        self.robot.write_joint_state_to_sim_index(position=joint_pos, velocity=joint_vel, env_ids=env_ids)
        self.robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)
