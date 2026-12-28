"""Camera-only people on the pitch. No bodies, contacts or policy-side annotations."""

import torch
import warp as wp

from shoumen.perception import walkers
from shoumen.perception.ego_depth import EGO


@wp.func
def _surface(ray: wp.vec3, center: wp.vec3, radii: wp.vec3, nearest: float):
    # Unnormalised optical ray has z=1. Its parameter is axial depth in metres.
    a = wp.cw_div(ray, radii)
    b = wp.cw_div(center, radii)
    aa = wp.dot(a, a)
    ab = wp.dot(a, b)
    disc = ab * ab - aa * (wp.dot(b, b) - 1.0)
    if disc > 0.0:
        z = (ab - wp.sqrt(disc)) / aa
        if z > 0.0 and z < nearest:
            return z
    return nearest


@wp.kernel
def _render(
    depth: wp.array3d(dtype=float),
    lanes: wp.array(dtype=wp.int32),
    camera: wp.array(dtype=wp.vec3),
    optical: wp.array(dtype=wp.quat),
    bodies: wp.array2d(dtype=wp.vec4),
    lens: wp.vec4,
):
    row, v, u = wp.tid()
    i = lanes[row]
    if bodies[i, 0][0] == 0.0:
        return
    ray = wp.quat_rotate(optical[i], wp.vec3((float(u)-lens[2])/lens[0], (float(v)-lens[3])/lens[1], 1.0))
    raw = depth[i, v, u]
    nearest = float(6.01)
    if raw > 0.0 and raw < nearest:
        nearest = raw
    for j in range(2):
        p = bodies[i, j]
        if p[0] > 0.0:
            # Reject rays that miss a vertical cylinder around the whole person.
            base = wp.vec3(p[0], p[1], 0.0) - camera[i]
            cross = base[0] * ray[1] - base[1] * ray[0]
            if cross*cross <= 0.16 * (ray[0]*ray[0] + ray[1]*ray[1]):
                h = p[2]
                r = p[3]
                # Keep a ball-sized head even for a crouching figure.
                head = base + wp.vec3(-0.055, 0.0, h)
                nearest = _surface(ray, head, wp.vec3(r, r, 1.10*r), nearest)
                neck = base + wp.vec3(-0.025, 0.0, h-0.13)
                nearest = _surface(ray, neck, wp.vec3(0.063, 0.065, 0.10), nearest)
                hip = 0.51*h - 0.12
                torso = base + wp.vec3(0.0, 0.0, (hip+h-0.13)*0.5)
                nearest = _surface(ray, torso, wp.vec3(0.14, 0.21, (h-hip)*0.5), nearest)
                for side in range(2):
                    sign = 2.0*float(side) - 1.0
                    arm = torso + wp.vec3(-0.045, sign*0.224, -0.04)
                    nearest = _surface(ray, arm, wp.vec3(0.064, 0.064, (h-hip)*0.44), nearest)
                    leg = base + wp.vec3(0.0, sign*0.103, 0.52*hip)
                    nearest = _surface(ray, leg, wp.vec3(0.092, 0.084, 0.60*hip), nearest)
    if nearest <= 6.0 and (raw != nearest):
        depth[i, v, u] = nearest


@wp.kernel
def _walkers(
    depth: wp.array3d(dtype=float),
    lanes: wp.array(dtype=wp.int32),
    camera: wp.array(dtype=wp.vec3),
    optical: wp.array(dtype=wp.quat),
    bodies: wp.array4d(dtype=float),
    present: wp.array2d(dtype=wp.int32),
    lens: wp.vec4,
):
    row, v, u = wp.tid()
    i = lanes[row]
    ray = wp.quat_rotate(optical[i], wp.vec3((float(u)-lens[2])/lens[0], (float(v)-lens[3])/lens[1], 1.0))
    raw = depth[i, v, u]
    nearest = float(6.01)
    if raw > 0.0 and raw < nearest:
        nearest = raw
    for person in range(2):
        if present[row, person] != 0:
            # Broad-phase cylinder encloses the entire swinging pose.
            x = bodies[row, person, 2, 0] - camera[i][0]
            y = bodies[row, person, 2, 1] - camera[i][1]
            cross = x * ray[1] - y * ray[0]
            if cross*cross <= 0.49 * (ray[0]*ray[0] + ray[1]*ray[1]):
                for j in range(bodies.shape[2]):
                    center = wp.vec3(bodies[row,person,j,0], bodies[row,person,j,1], bodies[row,person,j,2])
                    radii = wp.vec3(bodies[row,person,j,3], bodies[row,person,j,4], bodies[row,person,j,5])
                    q = wp.quat(bodies[row,person,j,6], bodies[row,person,j,7],
                                bodies[row,person,j,8], bodies[row,person,j,9])
                    nearest = _surface(wp.quat_rotate_inv(q, ray), wp.quat_rotate_inv(q, center-camera[i]),
                                       radii, nearest)
    if nearest <= 6.0 and raw != nearest:
        depth[i, v, u] = nearest


class PitchPeople:
    """Fixed and moving distractors, sampled once per episode in pitch coordinates."""

    def __init__(self, origins, seed):
        wp.init()
        self.origins = origins
        self.rng = torch.Generator(device=origins.device).manual_seed(seed ^ 0x517E)
        self.lanes = torch.arange(len(origins), device=origins.device, dtype=torch.int32)
        # [pitch, person, (x, y, head height, head radius, lateral swing, phase)]
        self.layout = origins.new_zeros((len(origins), 2, 6))
        self.frame = origins.new_zeros(len(origins))
        self.walking = False
        self.mix_with_clear = False
        self.record_occlusion = False
        self.occluded = None

    @property
    def active(self):
        return self.layout[:, 0, 0] > 0

    def reset(self, ids):
        u = torch.rand((len(ids), 2, 8), generator=self.rng, device=self.origins.device)
        if self.walking:
            layout = walkers.sample(u)
            if self.mix_with_clear:
                # This uniform draw is independent of both walkers' trajectories.
                layout[u[:, 1, 0] < .30] = 0.
            self.layout[ids] = layout
            self.frame[ids] = 0.
            return
        # 30% clear pitch, 45% one person, 25% two people.
        present = u[:, :1, 0] < u.new_tensor([.70, .25])
        x = (2.0 + 3.2*u[..., 1]) * present
        y = (2*u[..., 2] - 1) * 1.55
        h = torch.where(u[..., 3] < .45, .68 + .50*u[..., 4], 1.38 + .40*u[..., 4])
        r = .08 + .03*u[..., 5]
        amplitude = torch.where(u[..., 6] < .5, 0., .25 + (u[..., 6]-.5))
        self.layout[ids] = torch.stack((x, y, h, r, amplitude, 6.283185*u[..., 7]), -1)
        self.frame[ids] = 0.

    def head_centers(self):
        if self.walking:
            return walkers.head_centers(self.layout, self.frame / EGO.hz)
        heads = self.centers()
        heads[..., 0] -= .055
        return heads

    def centers(self):
        if self.walking:
            return walkers.head_centers(self.layout, self.frame / EGO.hz)
        bodies = self.layout[..., :4].clone(memory_format=torch.contiguous_format)
        bodies[..., 1] += self.layout[..., 4] * torch.sin(self.layout[..., 5] + (1.6/EGO.hz)*self.frame[:, None])
        return bodies

    def render(self, depth, position, optical, ids=None):
        """Compose immediately after a fresh Newton render, before sensor noise/pooling."""
        lanes = self.lanes if ids is None else ids.to(torch.int32).contiguous()
        if not len(lanes):
            return
        before = depth.clone() if self.record_occlusion else None
        camera = (position - self.origins).contiguous()
        if self.walking:
            layout = self.layout[lanes]
            bodies = walkers.parts(layout, self.frame[lanes] / EGO.hz)
            present = (layout[..., 0] > 0).to(torch.int32)
            kernel, geometry = _walkers, [wp.from_torch(bodies), wp.from_torch(present)]
        else:
            bodies = self.centers()
            kernel, geometry = _render, [wp.from_torch(bodies, dtype=wp.vec4)]
        wp.launch(kernel, dim=(len(lanes), EGO.height, EGO.width),
                  inputs=[wp.from_torch(depth), wp.from_torch(lanes), wp.from_torch(camera, dtype=wp.vec3),
                          wp.from_torch(optical.contiguous(), dtype=wp.quat), *geometry, wp.vec4(*EGO.intrinsics)],
                  device=str(depth.device), stream=wp.stream_from_torch(depth.device) if depth.is_cuda else None)
        if before is not None:
            self.occluded = (before != depth) & torch.isfinite(depth) & (depth > 0.)
        if ids is None:
            self.frame.add_(1)
        else:
            self.frame[ids] += 1
