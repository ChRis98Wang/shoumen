"""Short-horizon ball offsets from the two front feet, before a save is committed."""

import torch
from torch import nn

from shoumen.perception.ego_depth import EGO
from shoumen.perception.head_camera import rotation_from_xyzw
from shoumen.soccer.shooting import GRAVITY
from shoumen.timing import CONTROL_HZ, KEY_STEPS


# Predictor output order is jump, sidestep, dive, independent of policy IDs.
SKILL_KEY_STEPS = (KEY_STEPS[3], KEY_STEPS[1], KEY_STEPS[2])


def front_toes(q):
    """T1-V2 FK from FL/FR encoders, including the toe collision-centre offset."""
    roll, hip, knee = q[..., :6].unflatten(-1, (2, 3)).unbind(-1)
    a = hip + knee
    side = q.new_tensor((1., -1.))
    x = 0.1734 - 0.215 * hip.sin() - 0.021555 * a.cos() - 0.21628 * a.sin()
    z = -0.215 * hip.cos() + 0.021555 * a.sin() - 0.21628 * a.cos()
    y = side * 0.10615
    return torch.stack((x, side * 0.06 + y * roll.cos() - z * roll.sin(),
                        y * roll.sin() + z * roll.cos()), -1)


def level(vector, tilt):
    """Remove roll and pitch using gravity, leaving heading attached to the robot."""
    roll, pitch = tilt.unbind(-1)
    x, y, z = vector.unbind(-1)
    y, z = roll.cos() * y - roll.sin() * z, roll.sin() * y + roll.cos() * z
    return torch.stack((pitch.cos() * x + pitch.sin() * z, y, pitch.cos() * z - pitch.sin() * x), -1)


def relative_measurement(optical, q, tilt, mount):
    """At exposure, use only measured XYZ, leg encoders and IMU tilt."""
    rotation = rotation_from_xyzw(optical.new_tensor(mount.optical_to_base_xyzw))
    ball = optical @ rotation.T + optical.new_tensor(mount.translation_m)
    toes = front_toes(q)
    offset = level(ball - toes.mean(-2), tilt)
    gap = (toes[..., 0, :] - toes[..., 1, :]).norm(dim=-1, keepdim=True)
    return torch.cat((offset, tilt, gap), -1)


def history(samples, ages, visible):
    """Pack four causal exposure slots oldest-first. Negative ages mean undelivered."""
    if samples.shape[-2:] != (4, 6) or ages.shape != samples.shape[:-1] or visible.shape != ages.shape:
        raise ValueError("Expected [...,4,6] measurements and [...,4] ages and valid flags")
    valid = visible & samples.isfinite().all(-1) & (ages >= 0.) & (ages <= .501)
    # Skip misses when detecting repeated or out-of-order exposures.
    earliest_age = torch.where(valid, ages, torch.inf).cummin(dim=-1).values
    valid = torch.cat((valid[..., :1], valid[..., 1:] & (
        earliest_age[..., :-1] - ages[..., 1:] > 1e-5)), dim=-1)
    slots = torch.cat((samples, ages[..., None], valid[..., None].to(samples.dtype)), -1)
    return torch.where(valid[..., None], slots, 0.)


def latest_pair(x):
    """Select the last two distinct hits, keeping their actual ages."""
    indices = torch.arange(4, device=x.device).expand(x.shape[:-1])
    selected = torch.where(x[..., 7] > 0, indices, -1).topk(2, dim=-1).values.flip(-1)
    pair = x.gather(-2, selected.clamp_min(0)[..., None].expand(*selected.shape, 8))
    return torch.where((selected >= 0)[..., None], pair, 0.)


def physical_forecast(x, forecast_steps=SKILL_KEY_STEPS):
    """Forecast offsets at jump, sidestep, dive key times using two observations."""
    first, last = latest_pair(x).unbind(-2)
    dt = first[..., 6] - last[..., 6]
    valid = (first[..., 7] > 0) & (dt > 0.) & (dt <= .301) & (last[..., 6] <= EGO.max_age_s + 1e-6)
    velocity = (last[..., :3] - first[..., :3]) / dt.clamp_min(.01)[..., None]
    valid &= (velocity.norm(dim=-1) < 12.) & (velocity[..., 0] < -0.2)
    h = last[..., 6, None] + x.new_tensor([step / CONTROL_HZ for step in forecast_steps])
    position = last[..., None, :3] + velocity[..., None, :] * h[..., None]
    position[..., 2] -= 0.5 * GRAVITY * h * (h + dt[..., None])
    rolling = (torch.maximum(first[..., 2], last[..., 2]) < .158) & (velocity[..., 2].abs() < .65)
    delta = last[..., :2] - first[..., :2]
    length = delta.norm(dim=-1).clamp_min(1e-5)
    k = EGO.roll_time_curvature_s_m2
    b = (dt.clamp_min(.01) / length + .5 * k * length)[..., None]
    travel = 2 * h / (b + (b.square() + 2 * k * h).sqrt())
    along = last[..., None, :2] + (delta / length[..., None])[..., None, :] * travel[..., None]
    ground = torch.cat((along, last[..., 2, None, None].expand_as(position[..., 2:])), -1)
    result = torch.where(rolling[..., None, None], ground, position)
    return torch.where(valid[..., None, None], result, 0.), valid


class RelativePredictor(nn.Module):
    """A bounded residual on a shared forecast. No hidden state crosses shots."""

    def __init__(self, variant="gru", *, forecast_steps=SKILL_KEY_STEPS):
        super().__init__()
        self.forecast_steps = tuple(forecast_steps)
        self.variant = variant
        if variant == "gru":
            self.encoder = nn.GRU(input_size=8, hidden_size=64, batch_first=True)
            width = 64
        elif variant in ("mlp2", "mlp4"):
            size, width = (16, 109) if variant == "mlp2" else (32, 102)
            self.encoder = nn.Sequential(nn.Linear(size, width), nn.ELU(), nn.Linear(width, width), nn.ELU())
        else:
            raise ValueError(variant)
        self.head = nn.Linear(width, 9)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def residual(self, x):
        if self.variant == "gru":
            _, h = self.encoder(x)
            encoded = h[0]
        else:
            rows = latest_pair(x) if self.variant == "mlp2" else x
            encoded = self.encoder(rows.flatten(1))
        return 0.25 * self.head(encoded).tanh().unflatten(-1, (3, 3))

    def forward(self, x):
        prior, valid = physical_forecast(x, self.forecast_steps)
        return torch.where(valid[:, None, None], prior + self.residual(x), 0.), valid
