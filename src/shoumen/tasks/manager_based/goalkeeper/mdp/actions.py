"""A normalized policy action controls a window of torque-limited 1 ms steps."""

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from shoumen.assets.t1_body import LEG_JOINTS
from shoumen.sim.gpu_physics import T1GPUStep


class LegAction(ActionTerm):
    """Apply the leg targets and preserve the final state before same-step reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._raw = torch.zeros(env.num_envs, len(LEG_JOINTS), device=env.device)
        self._control = None
        self._result = None

    @property
    def action_dim(self):
        return len(LEG_JOINTS)

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        if self._control is None:
            return self._env.body.stance.expand(self.num_envs, -1)
        return self._control.filtered

    def reset(self, env_ids=None):
        self._raw[slice(None) if env_ids is None else env_ids] = 0

    def process_actions(self, actions):
        env = self._env
        self._raw.copy_(actions)
        self._control = env.core.begin_control(actions)
        env.cfg.decimation = self._control.substeps
        self._result = None
        self._ticks = 0
        self._collision = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._airborne = torch.zeros_like(self._collision)
        if env.physics_diagnostics is not None:
            # Post-mirroring and preparation masking, in the physical joint order.
            env.physics_diagnostics.begin_control(self._control.target, self._control.substeps, env.body)

    def _read_contacts(self):
        env = self._env
        env.on_physics_tick()
        contacts = env.body.contacts()
        if env.physics_diagnostics is not None:
            env.physics_diagnostics.sample(env.body, contacts)
        self._collision |= contacts.self_contact
        self._airborne |= ~(contacts.loaded.any(dim=1) | contacts.nonfoot_ground)
        return contacts.loaded

    def apply_actions(self):
        if self._ticks:
            self._read_contacts()
        env = self._env
        if env.physics_diagnostics is None:
            self._torque = env.body.control(self._control.filtered)
        else:
            self._torque = env.body.control(self._control.filtered, diagnostics=env.physics_diagnostics)
        self._ticks += 1

    def finish(self):
        """Resolve the last tick once, shared by both termination terms and reward."""
        if self._result is None:
            if self._ticks != self._control.substeps:
                raise RuntimeError("Incomplete T1 control window")
            env = self._env
            loaded = self._read_contacts()
            feedback = env.body.feedback()
            window = T1GPUStep(feedback, self._torque, loaded, self._collision, self._airborne)
            reward, failed, timeout, info = env.core.finish_control(self._control, window)
            if env.record_evaluation:
                info["base_z_m"] = info["base_z_m"].clone()
                info["joint_error_rad"] = feedback.q - env.body.stance
                info["base_velocity"] = feedback.base_velocity.clone()
            env.augment_info(info)
            env.extras.update(info)
            self._result = reward, failed, timeout
        return self._result


@configclass
class LegActionCfg(ActionTermCfg):
    class_type: type = LegAction
    asset_name: str = "robot"
