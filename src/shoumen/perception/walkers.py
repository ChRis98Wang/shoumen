"""Deterministic pitch-local walking poses shared by the depth camera and the desktop viewer.

Each layout row stores a loop centre, nominal head height, head radius, signed
lateral excursion and initial phase. No dependency on the ball or physics.
"""

import math

import torch


def sample(u):
    """One or two pedestrians per pitch, with independent speeds and directions."""
    # When both walkers are present, give them separate longitudinal bands.
    second = u[:, :1, 0] < .45
    band = u.new_tensor([2.55, 4.45])
    x = torch.where(second, band + .55 * (u[..., 1] - .5), 2.45 + 2.2 * u[..., 1])
    x[:, 1] *= second[:, 0]
    y = 1.6 * u[..., 2] - .8
    height = 1.22 + .5 * u[..., 3]
    radius = .08 + .03 * u[..., 4]
    swing = (.79 + .46 * u[..., 5]) * torch.where(u[..., 6] < .5, -1., 1.)
    return torch.stack((x, y, height, radius, swing, math.tau * u[..., 7]), -1)


def _path(layout, seconds):
    x, y, h, radius, swing, start = layout.unbind(-1)
    t = torch.as_tensor(seconds, device=x.device, dtype=x.dtype).reshape(-1, 1)
    omega = .72 + .38 * (h - 1.22) + .12 * start.sin()
    angle = start + omega * t
    # Smooth bounded turns, never teleport at the pitch edge or on a seek.
    rx = .45 + .11 * start.cos()
    cx, cy = x + rx * angle.cos(), y + swing * angle.sin()
    vx, vy = -omega * rx * angle.sin(), omega * swing * angle.cos()
    yaw = torch.atan2(vy, vx)
    stride = (t * (.75 + .16 * omega) + start / math.tau).remainder(1.)
    bob = -.012 * (2 * math.tau * stride).cos()
    return cx, cy, h, radius, yaw, stride, bob, (vx.square() + vy.square()).sqrt()


def head_centers(layout, seconds):
    x, y, h, radius, yaw, _, bob, _ = _path(layout, seconds)
    return torch.stack((x + .035 * yaw.cos(), y + .035 * yaw.sin(), h + bob, radius), -1)


def parts(layout, seconds):
    """Return [pitch, person, part, xyz + radii + xyzw] for arbitrary replay times."""
    x, y, h, r, yaw, stride, bob, speed = _path(layout, seconds)
    c, s = yaw.cos(), yaw.sin()
    cy, sy = (.5 * yaw).cos(), (.5 * yaw).sin()
    zero = torch.zeros_like(h)
    segments = []

    def add(dx, dy, z, rx, ry, rz, pitch=0.):
        # Rotate about lateral Y, then turn the whole figure about world Z.
        half = .5 * (pitch + zero)
        cp, sp = half.cos(), half.sin()
        segments.append(torch.stack((x + dx*c - dy*s, y + dx*s + dy*c, z, rx + zero, ry + zero, rz + zero,
                                     -sy*sp, cy*sp, sy*cp, cy*cp), -1))

    def limb(x0, z0, x1, z1, lateral, radius):
        dx, dz = x0 - x1, z0 - z1
        add((x0+x1)*.5, lateral, (z0+z1)*.5, radius, radius,
            .5 * (dx.square() + dz.square()).sqrt() + radius * .55, torch.atan2(dx, dz))

    hip = .52 * h + bob
    shoulder = h - .185 + bob
    add(.035, 0., h + bob, r, r, 1.1*r)
    add(.017, 0., shoulder + .06, .064, .067, .108)
    add(0., 0., (hip+shoulder)*.5, .138, .205, (shoulder-hip)*.5 + .094)
    for side in (1, -1):
        phase = (stride + (0. if side == 1 else .5)).remainder(1.)
        # A planted foot travels backwards in body coordinates. During
        # swing it lifts, moves forward and lands before the other lifts.
        travel = speed * .255
        swing = (2 * phase - 1).clamp_min(0.)
        lift = .092 * (math.pi * swing).sin().square()
        foot = torch.where(phase < .5, 1 - 4 * phase, -(math.pi * swing).cos()) * travel
        ankle = .063 + lift
        drop = hip - ankle
        distance = (foot.square() + drop.square()).sqrt()
        bend = ((.264 * h).square() - .25 * distance.square()).clamp_min(0.).sqrt()
        knee = .5 * foot + bend * drop / distance
        knee_z = .5 * (hip + ankle) + bend * foot / distance
        # Opposite arm swing with a slight elbow bend.
        angle = -.37 * (phase * math.tau).cos() * speed
        length = .18 * h
        elbow, elbow_z = length * angle.sin(), shoulder - length * angle.cos()
        wrist = elbow + length * (angle + .29).sin()
        wrist_z = elbow_z - length * (angle + .29).cos()
        limb(zero, shoulder, elbow, elbow_z, .212 * side, .062)
        limb(elbow, elbow_z, wrist, wrist_z, .212 * side, .048)
        limb(zero, hip, knee, knee_z, .098 * side, .090)
        limb(knee, knee_z, foot, ankle, .098 * side, .067)
        add(foot + .045, .098 * side, .049 + lift, .128, .062, .049)
    return torch.stack(segments, 2)
