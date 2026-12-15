"""On-policy distillation of an Intercept teacher into a sensor-only actor."""

import torch
from torch.distributions import Categorical, Normal, kl_divergence

from shoumen.learning.intercept_policy import InterceptPolicy

STUDENT_FORMAT = "shoumen-intercept-student-v1"


class DelayedSubmission:
    """A relative Planner with a single deferred launch."""

    def _submit(self, action):
        if action.shape != (self.num_envs, 15):
            raise ValueError("Expected [B,15] Intercept student action")
        delay = action[:, -1]
        torch._assert_async(((delay >= 0) & (delay <= 2) & (delay == delay.long())).all(),
                            "Expected a 0/1/2 control delay")
        eligible, commit = super()._submit(action[:, :14])
        # RelativePlannerEnv already gated by its causal forecast and added preparation.
        self.core._start.add_(commit.long() * delay.long())
        return eligible, commit


class PairedCapture(DelayedSubmission):
    """Mixin for RelativePlannerEnv. Leave the sensor path and policy obs untouched."""

    def _init_sim(self, *args, **kwargs):
        super()._init_sim(*args, **kwargs)
        self._teacher_xyz = torch.zeros_like(self._ball_history)
        self._teacher_valid = torch.zeros_like(self._visible_history)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._teacher_xyz[env_ids] = 0.
        self._teacher_valid[env_ids] = False
        self._teacher_xyz[env_ids, -1] = self._ball_in_g()[env_ids]
        self._teacher_valid[env_ids, -1] = True

    def _run_control(self, acquire):
        result = super()._run_control(acquire)
        # Collect at 30 Hz even when there is no new camera exposure.
        self._teacher_xyz = torch.cat((self._teacher_xyz[:, 1:], self._ball_in_g()[:, None]), 1)
        self._teacher_valid = torch.roll(self._teacher_valid, -1, 1)
        self._teacher_valid[:, -1] = True
        return result

    @torch.no_grad()
    def teacher_observation(self):
        from shoumen.learning.intercept_features import pack_teacher_observation
        return pack_teacher_observation(self, self._teacher_xyz, self._teacher_valid)


def make_student(device):
    model = InterceptPolicy(obs_dim=205).to(device)
    model.critic.requires_grad_(False)
    model.prediction_head.requires_grad_(False)
    return model


def student_checkpoint(student, identity, updates):
    """Exclude the unused value/forecast heads, teacher and all simulator state."""
    if student.obs_dim != 205 or identity["vision_mode"] != "relative-depth":
        raise ValueError("Only the 205D relative-depth actor is a student")
    return {
        "format": STUDENT_FORMAT, "identity": identity, "updates": updates,
        "actor": {k: p.detach().cpu() for k, p in student.named_parameters() if p.requires_grad},
    }


def restore_student(checkpoint, identity, device):
    """Restore a sensor-only student after checking the physical input pairing."""
    if checkpoint.get("format") != STUDENT_FORMAT or checkpoint["updates"] < 1:
        raise ValueError("Expected a trained Intercept student")
    source = checkpoint["identity"]
    if (source.get("vision_mode") != "relative-depth" or source.get("obs_dim") != 205
            or source.get("action_dim") != 15 or source.get("action_protocol") != "skill-curve-gap-delay"):
        raise ValueError("Invalid student observation or action protocol")
    for key in ("predictor_sha256", "calibration_sha256", "low_level_sha256", "residual_sha256"):
        if source[key] != identity[key]:
            raise ValueError(f"Student checkpoint differs from environment at {key}")
    student = make_student(device)
    actor = checkpoint["actor"]
    if (set(actor) != {k for k, p in student.named_parameters() if p.requires_grad}
            or not all(p.isfinite().all() for p in actor.values())):
        raise ValueError("Incomplete or nonfinite student actor")
    student.load_state_dict(student.state_dict() | actor)
    return student.eval().requires_grad_(False)


def distill_loss(student, teacher, sensor, truth):
    """Joint KL on eligible rows. Both policies apply the same invertible tanh."""
    with torch.no_grad():
        skills, delays, means, log_std, _ = teacher.heads(truth)
        skill_dist = Categorical(logits=skills, validate_args=False)
    s, d, m, l, _ = student.heads(sensor)
    skill_kl = kl_divergence(skill_dist, Categorical(logits=s, validate_args=False))
    delay_kl = kl_divergence(Categorical(logits=delays, validate_args=False),
                             Categorical(logits=d, validate_args=False))
    command_kl = kl_divergence(Normal(means, log_std.exp(), validate_args=False),
                               Normal(m, l.exp(), validate_args=False)).sum(-1)
    return (skill_kl + (skill_dist.probs[:, 1:] * (delay_kl + command_kl)).sum(-1)).mean()


def distill_rollout(env, student, teacher, optimizer, obs, steps, generator):
    """Pair observations before stepping. Only the student drives the robot."""
    rows = []
    with torch.no_grad():
        for _ in range(steps):
            truth = env.teacher_observation()
            action = student.act_with_latent(obs, generator=generator)[0]
            following, _, _, _, info = env.step(action)
            valid = student.eligible(obs) & teacher.eligible(truth) & ~info["invalid_transition"]
            rows.append((obs, truth, valid))
            obs = following["policy"]
    sensor, truth, mask = (torch.cat(tensors, 0) for tensors in zip(*rows))
    optimizer.zero_grad(set_to_none=True)
    sensor = sensor[mask]
    if not len(sensor):
        return obs, {"decisions": 0, "loss": None}
    loss = distill_loss(student, teacher, sensor, truth[mask])
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Intercept distillation loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), .5, error_if_nonfinite=True)
    optimizer.step()
    return obs, {"decisions": len(sensor), "loss": loss.item()}
