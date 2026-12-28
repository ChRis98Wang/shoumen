"""Exposure-synchronous depth and body measurements for the egocentric GRU."""

import torch
from torch import nn

from shoumen.perception.depth_cnn import CHANNELS, ENCODER_PROTOCOL, POOL32_PROTOCOL
from shoumen.perception.relative_memory import SKILL_KEY_STEPS, history, physical_forecast, relative_measurement
from shoumen.ego_clock import CAMERA_HZ, PLANNER_PREPARATION_STEPS, PREDICTOR_TIMING

FUSED_PROTOCOL = "relative-grip-proprio-v3"
FUSED_DIM = 36
RAW_DIM = 33  # 6 geometric/IMU + 12 joint displacements + 12 joint rates + 3 gyro
RATE_NOISE = (.05, .01)  # joint, gyro (rad/s), simulation assumptions
RATE_SCALE = (10., 5.)
FORECAST_STEPS = tuple(PLANNER_PREPARATION_STEPS + step for step in SKILL_KEY_STEPS)


def fusion_layout(*, cnn=False, pooled=False):
    layout = dict(
        features=["relative_xyz", "roll_pitch", "gap", "age", "seen",
                  "q_minus_stance", "dq_scaled", "gyro_body_scaled", "body_valid"],
        dims=[3, 2, 1, 1, 1, 12, 12, 3, 1],
        rate_scale_rad_s=list(RATE_SCALE), rate_noise_rad_s=list(RATE_NOISE),
        relative_frame="front-midpoint-gravity-aligned", angle_noise_rad=.005,
    )
    if PREDICTOR_TIMING != "standard":
        layout.update(ego_timing=PREDICTOR_TIMING, camera_hz=CAMERA_HZ, preparation_steps=PLANNER_PREPARATION_STEPS)
    if cnn:
        layout["features"].append("depth_cnn_local")
        layout["dims"].append(CHANNELS)
        layout["image_encoder"] = POOL32_PROTOCOL if pooled else ENCODER_PROTOCOL
        if pooled:
            layout["preconv"] = "nearest-valid-depth-adaptive-32x32"
    return layout


@torch.no_grad()
def exposure(optical, q, tilt, mount, stance, dq, gyro, *, noise_rng=None):
    """The policy boundary accepts only local signals measured at exposure."""
    if noise_rng is not None:
        noise = torch.randn((*q.shape[:-1], 15), device=q.device, dtype=q.dtype, generator=noise_rng)
        dq = dq + noise[..., :12] * RATE_NOISE[0]
        gyro = gyro + noise[..., 12:] * RATE_NOISE[1]
    return torch.cat((relative_measurement(optical, q, tilt, mount),
                      q - stance, dq / RATE_SCALE[0], gyro / RATE_SCALE[1]), -1)


def fused_history(samples, ages, visible):
    """Build four already-delivered slots. Body-only exposures survive missed detections."""
    if (samples.shape[-2] != 4 or samples.shape[-1] not in (RAW_DIM, RAW_DIM + CHANNELS)
            or ages.shape != samples.shape[:-1] or visible.shape != ages.shape):
        raise ValueError("Expected four exposures with 33 or 49 raw channels and matching ages and detections")
    descriptor, samples = samples[..., RAW_DIM:], samples[..., :RAW_DIM]
    if descriptor.shape[-1]:
        visible = visible & descriptor.isfinite().all(-1)
    body = samples[..., 3:].isfinite().all(-1) & (ages >= 0.) & (ages <= .501)
    oldest = torch.where(body, ages, torch.inf).cummin(dim=-1).values
    body = torch.cat((body[..., :1], body[..., 1:] & (oldest[..., :-1] - ages[..., 1:] > 1e-5)), -1)
    slots = history(samples[..., :6], ages, visible & body)
    synced = torch.cat((slots[..., :3], samples[..., 3:6], ages[..., None],
                        slots[..., 7:8], samples[..., 6:], body[..., None].to(samples.dtype)), -1)
    if descriptor.shape[-1]:
        synced = torch.cat((synced, torch.where(slots[..., 7:8] > 0, descriptor, 0.)), -1)
    return torch.where(body[..., None], synced, 0.)


class ProprioGRU(nn.Module):
    """A short four-exposure memory. Each forward starts with zero hidden state."""

    def __init__(self, *, cnn=False):
        super().__init__()
        self.input_dim = FUSED_DIM + (CHANNELS if cnn else 0)
        self.encoder = nn.GRU(self.input_dim, 64, batch_first=True)
        self.head = nn.Linear(64, 9)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def residual(self, x):
        if x.ndim != 3 or x.shape[1:] != (4, self.input_dim):
            raise ValueError(f"Expected [B,4,{self.input_dim}] synchronized depth and proprioception")
        _, hidden = self.encoder(x)
        return .25 * self.head(hidden[0]).tanh().unflatten(-1, (3, 3))

    def forward(self, x):
        # Body observations never substitute for two independently detected ball positions.
        prior, valid = physical_forecast(x[..., :8], FORECAST_STEPS)
        return torch.where(valid[:, None, None], prior + self.residual(x), 0.), valid
