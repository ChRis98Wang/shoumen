"""Sensor-only inputs to frozen grip_v1. No scene, ball or world pose in the observation builder."""

import torch
from shoumen.perception.relative_memory import front_toes, level
from shoumen.learning.observations import skill_observation
from shoumen.learning.front_pair import append_gap_observation


def stance_anchor(first):
    toes = level(front_toes(first[:, :12]), first[:, None, 12:14])
    toes[..., 2] += 0.022 - toes[..., 2].mean(1, keepdim=True)
    return toes


def local_observation(sensors, yaw0, targets, points, age, gap):
    q = sensors[:, :, :12]
    tilt = sensors[:, :, 12:14]
    delta = sensors[:, :, 14] - yaw0[:, None]
    rel = torch.atan2(delta.sin(), delta.cos())
    angles = torch.cat((tilt, rel[..., None]), -1)
    active = (age >= 0) & (age < 15)
    curve = torch.where(active[:, None, None], points, points[:, :1])
    phase = age.clamp(0, 15).to(q.dtype) / 15
    out = skill_observation(curve, phase, q, angles, targets)
    toe = front_toes(q[:, -1])
    return append_gap_observation(out, gap, (toe[:, 0] - toe[:, 1]).norm(dim=-1))


def install_local(e):
    c = e.core
    if type(c).__name__ != "T1GripGPUEnv" or c.obs_dim != 438:
        raise ValueError("Expected frozen 438-channel T1 grip controllers")
    original = c._reset_episodes
    yaw0 = c._stance.new_zeros(e.num_envs)
    # Consume the same local q/tilt sensor and body-rate simulator as the vision
    # path. Do not even concatenate the simulator's global heading.
    integral = yaw0.clone()
    rate = yaw0.clone()
    c._local_input = c._stance.new_zeros(e.num_envs, 18)

    def noisy(feedback):
        sample = torch.cat((feedback.q, feedback.rpy[:, :2], yaw0[:, None]), dim=1)
        if c.randomize:
            noise = torch.randn(sample.shape, device=c.device, dtype=sample.dtype, generator=c._rng)
            sample[:, :14] += c._sensor_std * noise[:, :14]
        if feedback is c._initial:
            return sample
        _, gyro = e.body.proprioceptive_rates(feedback)
        roll, pitch = sample[:, 12], sample[:, 13]
        cosine = pitch.cos()
        current = (roll.sin() * gyro[:, 1] + roll.cos() * gyro[:, 2]) / cosine.clamp_min(0.1)
        current = torch.where(cosine >= 0.1, current, 0.0)
        integral.add_((rate + current) / 60)
        rate.copy_(current)
        sample[:, 14] = integral
        c._local_input = torch.cat((sample[:, :14], gyro, integral[:, None]), 1)
        return sample

    c._noisy_feedback = noisy

    def reset(mask, side=None):
        original(mask, side)
        first = c._sensors[:, -1]
        integral.masked_fill_(mask, 0.0)
        rate.masked_fill_(mask, 0.0)
        initial = torch.cat((first[:, :14], first.new_zeros(e.num_envs, 4)), 1)
        c._local_input = torch.where(mask[:, None], initial, c._local_input)
        # The planner sets STAND and rebuilds its waiting curve just after this call.
        c._initial_feet = torch.where(mask[:, None, None], stance_anchor(first), c._initial_feet)

    def observe():
        return local_observation(c._sensors, yaw0, c._targets, c._points, c._frame - c._start, c._gap_command)

    c._reset_episodes = reset
    c._observation = observe
