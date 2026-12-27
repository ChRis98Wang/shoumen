"""Single size-3 ball from rectified head depth. No renderer labels or colour."""

from dataclasses import dataclass

import torch

from shoumen.ego_clock import PLANNER_HZ
from shoumen.perception.d435i import D435I_PROFILE
from shoumen.soccer.shooting import BALL, GRAVITY


@dataclass(frozen=True)
class EgoDepthConfig:
    width: int = 288
    height: int = 190
    hz: int = PLANNER_HZ
    mount_offset_m: float = 0.01
    mount_angle_deg: float = 1.0
    scale_error: float = 0.01
    noise_floor_m: float = 0.002
    noise_per_m2: float = 0.001
    max_holes: float = 0.03
    max_miss: float = 0.05
    delay_s: tuple[float, float] = (0.080, 0.105)
    plane_m: float = 0.40
    max_age_s: float = 0.20
    roll_time_curvature_s_m2: float = 0.065

    @property
    def intrinsics(self):
        p = D435I_PROFILE
        sx, sy = self.width / p.width, self.height / p.height
        return p.fx * sx, p.fy * sy, (p.cx + 0.5) * sx - 0.5, (p.cy + 0.5) * sy - 0.5


EGO = EgoDepthConfig()


class DepthBallDetector:
    """Find a compact foreground surface, then fit its known-radius sphere."""

    def __init__(self, device):
        # Search at stride 3. Only the local sphere fit needs full pixel resolution.
        v, u = torch.meshgrid(torch.arange(1, EGO.height, 3, device=device),
                              torch.arange(1, EGO.width, 3, device=device), indexing="ij")
        self.u, self.v = u.flatten(), v.flatten()
        axis = torch.linspace(-1.12, 1.12, 17, device=device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        # Square corners admit ground pixels at the depth of a rolling ball.
        disk = x.square() + y.square() <= 1.12**2
        self.dx, self.dy = x[disk], y[disk]
        self.eye = torch.eye(3, device=device)

    def _seed(self, depth, prob=None, threshold=None):
        fx, fy, _, _ = EGO.intrinsics
        z = depth[:, self.v, self.u]
        inverse = BALL.radius / (z.clamp_min(0.25) + BALL.radius)
        image = depth.flatten(1)
        # The inner samples should belong to the same cap. Outside the
        # silhouette we expect a depth jump, including on a rolling ball.
        score = torch.zeros_like(z)
        for du, dv in ((fx, 0), (-fx, 0), (0, fy), (0, -fy)):
            def sample(offset):
                u = (self.u + offset * du * inverse).round().long().clamp_(0, EGO.width - 1)
                v = (self.v + offset * dv * inverse).round().long().clamp_(0, EGO.height - 1)
                return image.gather(1, v * EGO.width + u)

            inner = sample(0.52)
            outer = sample(1.45)
            score += ((inner - z).abs() < 0.07).float() + ((outer - z).abs() > 0.15).float()
            score -= 0.1 * ((inner - z - 0.014).abs() / 0.07).clamp_max(1)
        score.masked_fill_((z < 0.25) | (z > 5.), -1.)
        if prob is not None:
            # No seed survives a missing CNN proposal. The geometric score
            # selects a cap within the learned foreground region.
            fused = (score + 1.5 * prob).masked_fill((prob < threshold) | (score < 4.5), -1.)
            best, idx = fused.max(1, keepdim=True)
            return self.u[idx], self.v[idx], z.gather(1, idx), best[:, 0] > 0.
        best, idx = score.max(1, keepdim=True)
        return self.u[idx], self.v[idx], z.gather(1, idx), best[:, 0] > 6.5

    @torch.no_grad()
    def __call__(self, depth):
        """Input [B,H,W] axial metres, output optical centre [B,3] and validity [B]."""
        if depth.ndim != 3 or depth.shape[1:] != (EGO.height, EGO.width):
            raise ValueError("Expected [B,190,288] axial depth")
        depth = torch.where(torch.isfinite(depth) & (depth > 0), depth, 0.)
        return self.fit(depth, *self._seed(depth))

    @torch.no_grad()
    def fit(self, depth, u0, v0, z0, candidate):
        """Refine a proposed surface point using the known ball radius."""
        fx, fy, cx, cy = EGO.intrinsics
        scale = BALL.radius / (z0 + BALL.radius).clamp_min(0.3)
        u = (u0 + self.dx * fx * scale).round().clamp_(0, EGO.width - 1)
        v = (v0 + self.dy * fy * scale).round().clamp_(0, EGO.height - 1)
        z = depth.flatten(1).gather(1, v.long() * EGO.width + u.long())
        x, y = (u - cx) / fx, (v - cy) / fy
        xyz = torch.stack((x * z, y * z, z), -1)
        cap = ((z - z0).abs() < 0.115) & (z > 0.20)
        n = cap.sum(1).clamp_min(1)
        # Initial direction from the silhouette. The mean depth on a visible
        # hemisphere is roughly 2R/3 closer to the camera than the centre.
        mean = (xyz * cap[..., None]).sum(1) / n[:, None]
        centre = mean + (2 * BALL.radius / 3) * torch.nn.functional.normalize(mean, dim=-1)
        for _ in range(3):
            delta = centre[:, None, :] - xyz
            distance = delta.norm(dim=-1).clamp_min(1e-6)
            residual = distance - BALL.radius
            normal = delta / distance[..., None]
            weights = cap / (1. + (residual / 0.02).square())
            jt = (normal * weights[..., None]).transpose(1, 2)
            hessian = jt @ normal + 0.05 * self.eye
            step, _ = torch.linalg.solve_ex(hessian, jt @ residual[..., None])
            centre -= step.squeeze(-1)
        error = ((centre[:, None] - xyz).norm(dim=-1) - BALL.radius).abs()
        support = ((error < 0.035) & cap).sum(1)
        valid = candidate & (support >= 85) & (support > 0.78 * n) & (centre[:, 2] > 0.3)
        return torch.where(valid[:, None], centre, 0.), valid


class EgoBallTrack:
    """Timestamped, causal two-point tracker in the initial ground frame G."""

    def __init__(self, count, device):
        self.p = torch.zeros(count, 2, 3, device=device)
        self.t = torch.full((count, 2), -1., dtype=torch.float64, device=device)

    def reset(self, ids):
        self.p[ids] = 0.
        self.t[ids] = -1.

    @torch.no_grad()
    def push(self, points, stamp, valid, rows=slice(None)):
        t, p = self.t[rows], self.p[rows]
        take = valid & (stamp > t[:, 1]) & points.isfinite().all(1)
        self.p[rows] = torch.where(take[:, None, None], torch.stack((p[:, 1], points), 1), p)
        self.t[rows] = torch.where(take[:, None], torch.stack((t[:, 1], stamp), 1), t)

    @torch.no_grad()
    def features(self, now):
        """Six triplets and their masks, packed into the 24 planner vision inputs."""
        old, last = self.p.unbind(1)
        t0, t1 = self.t.unbind(1)
        age = (now - t1).float()
        dt = (t1 - t0).float()
        seen = (t1 >= 0) & (age >= -1e-6) & (age <= EGO.max_age_s + 1e-6)
        pair = seen & (t0 >= 0) & (dt > 0.) & (dt <= 0.201)
        velocity = (last - old) / dt.clamp_min(0.01)[:, None]
        rolling = (self.p[:, :, 2].amax(1) < BALL.radius + 0.09) & (velocity[:, 2].abs() < 0.65)
        gravity = torch.where(rolling, 0., -GRAVITY)
        # A secant gives velocity at its midpoint, not at the last exposure.
        velocity[:, 2] = torch.where(rolling, 0., velocity[:, 2] + gravity * (dt * 0.5 + age))
        track = pair & (velocity.norm(dim=1) < 12.)
        current = last + age[:, None] * velocity
        current[:, 2] = torch.where(rolling, BALL.radius, current[:, 2] - 0.5 * gravity * age.square())
        # Empirical rolling law for this Newton pitch: travel time at distance s
        # is s/v + k*s^2/2. Infer 1/v at the latest exposure from the secant.
        k = EGO.roll_time_curvature_s_m2
        delta = last[:, :2] - old[:, :2]
        distance = delta.norm(dim=1).clamp_min(1e-5)
        direction = delta / distance[:, None]
        inverse_speed = dt / distance + 0.5 * k * distance
        inverse_now = (inverse_speed.square() + 2 * k * age.clamp_min(0.)).sqrt().clamp_min(1e-4)
        advance = 2 * age / (inverse_speed + inverse_now)
        current[:, :2] = torch.where(rolling[:, None], last[:, :2] + direction * advance[:, None], current[:, :2])
        velocity[:, :2] = torch.where(rolling[:, None], direction / inverse_now[:, None], velocity[:, :2])
        eta = (current[:, 0] - EGO.plane_m) / (-velocity[:, 0]).clamp_min(0.1)
        y = current[:, 1] + eta * velocity[:, 1]
        z = current[:, 2] + eta * velocity[:, 2] + 0.5 * gravity * eta.square()
        remaining = eta / inverse_now
        eta = torch.where(rolling, eta + 0.5 * k * remaining.square(), eta)
        # A predicted floor impact before interception requires a new track.
        track &= current[:, 2] >= BALL.radius - 0.015
        crossing = track & (velocity[:, 0] < -0.2) & (eta >= 0.) & (eta <= 1.6) & (z >= BALL.radius - 0.015)
        timing = torch.stack((age, torch.where(pair, dt, 0.), (pair & rolling).float()), 1)
        slots = torch.stack((old, last, timing, velocity / 8., current, torch.stack((y, z, eta), 1)), 1)
        masks = torch.stack((pair, seen, seen, track, track, crossing), 1)
        return torch.where(masks[..., None], slots, 0.), masks
