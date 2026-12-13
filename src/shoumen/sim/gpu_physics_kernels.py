"""Device-side control, contact reporting and resets for the native T1 model."""

import warp as wp


@wp.struct
class T1Layout:
    bodies: int
    shapes: int
    coords: int
    dofs: int
    base: int
    ground: int
    q_index: wp.array[int]
    qd_index: wp.array[int]
    effort: wp.array[float]
    wheel_parent: wp.array[int]
    wheel_child: wp.array[int]
    wheel_axis: wp.array[wp.vec3]
    toe_body: wp.array[int]
    toe_center: wp.array[wp.vec3]
    foot_for_shape: wp.array[int]


@wp.struct
class EpisodeDynamics:
    kp_scale: wp.array2d[float]
    kd_scale: wp.array2d[float]
    ticks: wp.array[int]
    resets: wp.array[int]
    pulse_start: wp.array[int]
    pulse_wrench: wp.array[wp.spatial_vector]


@wp.struct
class ContactReport:
    support: wp.array[int]
    collision: wp.array[int]
    airborne: wp.array[int]
    peak_count: wp.array[int]


@wp.kernel(enable_backward=False)
def leg_pd(
    layout: T1Layout,
    dynamics: EpisodeDynamics,
    q: wp.array[float],
    qd: wp.array[float],
    target: wp.array2d[float],
    kp: float,
    kd: float,
    joint_force: wp.array[float],
    torque: wp.array2d[float],
):
    env, leg = wp.tid()
    q_idx = env * layout.coords + layout.q_index[leg]
    qd_idx = env * layout.dofs + layout.qd_index[leg]
    effort = layout.effort[leg]
    pd = kp * dynamics.kp_scale[env, leg] * (target[env, leg] - q[q_idx])
    pd -= kd * dynamics.kd_scale[env, leg] * qd[qd_idx]
    command = wp.clamp(pd, -effort, effort)
    joint_force[qd_idx] = command
    torque[env, leg] = command


@wp.kernel(enable_backward=False)
def apply_wrenches(
    layout: T1Layout,
    dynamics: EpisodeDynamics,
    report: ContactReport,
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    damping: float,
    pulse_ticks: int,
    body_force: wp.array[wp.spatial_vector],
):
    env = wp.tid()
    offset = env * layout.bodies
    report.support[env] = 0
    pulse_age = dynamics.ticks[env] - dynamics.pulse_start[env]
    if pulse_age >= 0 and pulse_age < pulse_ticks:
        base = offset + layout.base
        orientation = wp.transform_get_rotation(poses[base])
        wrench = dynamics.pulse_wrench[env]
        force = wp.quat_rotate(orientation, wp.spatial_top(wrench))
        torque = wp.quat_rotate(orientation, wp.spatial_bottom(wrench))
        body_force[base] = wp.spatial_vector(force, torque)

    for wheel in range(2):
        parent = offset + layout.wheel_parent[wheel]
        child = offset + layout.wheel_child[wheel]
        axis = wp.quat_rotate(wp.transform_get_rotation(poses[parent]), layout.wheel_axis[wheel])
        relative_omega = wp.spatial_bottom(velocities[child] - velocities[parent])
        torque = -damping * wp.dot(relative_omega, axis) * axis
        viscous = wp.spatial_vector(wp.vec3(0.0), torque)
        body_force[child] += viscous
        body_force[parent] -= viscous


@wp.kernel(enable_backward=False)
def read_contacts(
    layout: T1Layout,
    report: ContactReport,
    contact_count: wp.array[int],
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    shape_body: wp.array[int],
    contact_force: wp.array[wp.spatial_vector],
):
    contact = wp.tid()
    if contact == 0:
        wp.atomic_max(report.peak_count, 0, contact_count[0])
    if contact >= contact_count[0]:
        return
    force = wp.spatial_top(contact_force[contact])
    if wp.dot(force, force) <= 0.2 * 0.2:
        return
    a = shape_a[contact]
    b = shape_b[contact]
    if a % layout.shapes == layout.ground:
        wp.atomic_or(report.support, a // layout.shapes, layout.foot_for_shape[b % layout.shapes])
    elif b % layout.shapes == layout.ground:
        wp.atomic_or(report.support, b // layout.shapes, layout.foot_for_shape[a % layout.shapes])
    elif shape_body[a] >= 0 and shape_body[b] >= 0:
        wp.atomic_or(report.collision, a // layout.shapes, 1)


@wp.kernel(enable_backward=False)
def finish_tick(dynamics: EpisodeDynamics, report: ContactReport):
    env = wp.tid()
    if report.support[env] == 0:
        report.airborne[env] = 1
    dynamics.ticks[env] += 1


@wp.kernel(enable_backward=False)
def gather_feedback(
    layout: T1Layout,
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    joint_q: wp.array[float],
    leg_q: wp.array2d[float],
    base_pose: wp.array2d[float],
    base_velocity: wp.array2d[float],
    rpy: wp.array[wp.vec3],
    toes: wp.array2d[wp.vec3],
):
    env = wp.tid()
    offset = env * layout.bodies
    base = offset + layout.base
    pose = poses[base]
    velocity = velocities[base]
    for i in range(7):
        base_pose[env, i] = pose[i]
    for i in range(6):
        base_velocity[env, i] = velocity[i]
    for i in range(12):
        leg_q[env, i] = joint_q[env * layout.coords + layout.q_index[i]]
    for toe in range(2):
        toes[env, toe] = wp.transform_point(poses[offset + layout.toe_body[toe]], layout.toe_center[toe])

    orientation = wp.transform_get_rotation(pose)
    front = wp.quat_rotate(orientation, wp.vec3(1.0, 0.0, 0.0))
    left = wp.quat_rotate(orientation, wp.vec3(0.0, 1.0, 0.0))
    up = wp.quat_rotate(orientation, wp.vec3(0.0, 0.0, 1.0))
    rpy[env] = wp.vec3(
        wp.atan2(left[2], up[2]),
        wp.atan2(-front[2], wp.length(wp.vec2(front[0], front[1]))),
        wp.atan2(front[1], front[0]),
    )


@wp.struct
class BodyState:
    q: wp.array[wp.transform]
    qd: wp.array[wp.spatial_vector]


@wp.struct
class InertialProperties:
    mass: wp.array[float]
    inv_mass: wp.array[float]
    inertia: wp.array[wp.mat33]
    inv_inertia: wp.array[wp.mat33]
    com: wp.array[wp.vec3]


@wp.kernel(enable_backward=False)
def reset_bodies(
    mask: wp.array[bool],
    dynamics: EpisodeDynamics,
    layout: T1Layout,
    nominal_state: BodyState,
    nominal: InertialProperties,
    randomized: bool,
    seed: int,
    reseed: bool,
    count: int,
    mass_range: wp.vec2,
    inertia_range: wp.vec2,
    com_bound: float,
    state0: BodyState,
    state1: BodyState,
    body: InertialProperties,
):
    env, local = wp.tid()
    if not mask[env]:
        return
    index = env * layout.bodies + local
    state0.q[index] = nominal_state.q[local]
    state0.qd[index] = nominal_state.qd[local]
    state1.q[index] = nominal_state.q[local]
    state1.qd[index] = nominal_state.qd[local]
    if randomized:
        episode = int(0)
        if not reseed:
            episode = dynamics.resets[env]
        rng = wp.rand_init(seed ^ 0x497F7777, index + episode * count * layout.bodies)
        mass_scale = wp.randf(rng, mass_range[0], mass_range[1])
        inertia_scale = wp.randf(rng, inertia_range[0], inertia_range[1])
        offset = wp.vec3(wp.randf(rng, -com_bound, com_bound),
                         wp.randf(rng, -com_bound, com_bound),
                         wp.randf(rng, -com_bound, com_bound))
        body.mass[index] = nominal.mass[local] * mass_scale
        body.inv_mass[index] = nominal.inv_mass[local] / mass_scale
        body.inertia[index] = nominal.inertia[local] * inertia_scale
        body.inv_inertia[index] = nominal.inv_inertia[local] / inertia_scale
        body.com[index] = nominal.com[local] + offset


@wp.kernel(enable_backward=False)
def reset_episode(
    mask: wp.array[bool],
    dynamics: EpisodeDynamics,
    layout: T1Layout,
    randomized: bool,
    seed: int,
    reseed: bool,
    count: int,
    friction_range: wp.vec2,
    restitution_range: wp.vec2,
    gain_range: wp.vec2,
    pulse_latest: int,
    force_limit: wp.vec3,
    torque_limit: wp.vec3,
    friction: wp.array[float],
    restitution: wp.array[float],
):
    env = wp.tid()
    if not mask[env]:
        return
    dynamics.ticks[env] = 0
    episode = int(0)
    if not reseed:
        episode = dynamics.resets[env]
    dynamics.resets[env] = episode + 1
    if randomized:
        rng = wp.rand_init(seed, env + episode * count)
        ground = env * layout.shapes + layout.ground
        friction[ground] = wp.randf(rng, friction_range[0], friction_range[1])
        restitution[ground] = wp.randf(rng, restitution_range[0], restitution_range[1])
        for leg in range(12):
            dynamics.kp_scale[env, leg] = wp.randf(rng, gain_range[0], gain_range[1])
            dynamics.kd_scale[env, leg] = wp.randf(rng, gain_range[0], gain_range[1])
        dynamics.pulse_start[env] = wp.randi(rng, 0, pulse_latest + 1)
        force = wp.vec3(wp.randf(rng, -force_limit[0], force_limit[0]),
                        wp.randf(rng, -force_limit[1], force_limit[1]),
                        wp.randf(rng, -force_limit[2], force_limit[2]))
        torque = wp.vec3(wp.randf(rng, -torque_limit[0], torque_limit[0]),
                         wp.randf(rng, -torque_limit[1], torque_limit[1]),
                         wp.randf(rng, -torque_limit[2], torque_limit[2]))
        dynamics.pulse_wrench[env] = wp.spatial_vector(force, torque)
