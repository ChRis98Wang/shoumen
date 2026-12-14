"""PhysX articulation inspection. Wheel drives remain passive."""

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from shoumen.assets.t1_body import LEG_JOINTS, WHEELS


class JointPreview(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.joints, _ = self._asset.find_joints(LEG_JOINTS + WHEELS, preserve_order=True)
        self.legs = self.joints[:len(LEG_JOINTS)]
        data = self._asset.data
        self.stance = data.default_joint_pos.torch[:, self.legs]
        self.lower, self.upper = data.soft_joint_pos_limits.torch[:, self.legs].unbind(dim=-1)
        self._raw = torch.zeros_like(self.stance)
        self._target = self.stance.clone()

    @property
    def action_dim(self):
        return len(LEG_JOINTS)

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self._target

    def process_actions(self, actions):
        self._raw.copy_(actions)
        q = self.stance + self._env.cfg.action_scale * actions.clamp(-1, 1)
        self._target = q.clamp(self.lower, self.upper)

    def apply_actions(self):
        self._asset.set_joint_position_target_index(target=self._target, joint_ids=self.legs)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw[ids] = 0
        self._target[ids] = self.stance[ids]


@configclass
class PreviewActionCfg(ActionTermCfg):
    class_type: type = JointPreview
    asset_name: str = "robot"


def joint_state(env):
    joints = env.action_manager.get_term("legs").joints
    data = env.scene.articulations["robot"].data
    return torch.cat((data.joint_pos.torch[:, joints], data.joint_vel.torch[:, joints]), dim=-1)


def reset_pose(env, env_ids):
    robot = env.scene.articulations["robot"]
    ids = torch.arange(env.num_envs, device=env.device)[env_ids] if isinstance(env_ids, slice) else env_ids
    data = robot.data
    pose = data.default_root_pose.torch[ids].clone()
    pose[:, :3] += env.scene.env_origins[ids]
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch[ids], env_ids=ids)
    robot.write_joint_state_to_sim_index(position=data.default_joint_pos.torch[ids],
                                         velocity=data.default_joint_vel.torch[ids], env_ids=ids)


def time_out(env):
    return env.episode_length_buf >= env.max_episode_length


def zero_reward(env):
    return torch.zeros(env.num_envs, device=env.device)
