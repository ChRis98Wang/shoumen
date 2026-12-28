"""A walker may hide the ball from ToF but must leave Newton trajectories unchanged."""

import newton
import torch
import warp as wp

from shoumen.perception.ego_camera import EgoDepthCamera
from shoumen.perception.ego_depth import EGO
from shoumen.soccer.shooting import BALL
from shoumen.timing import PHYSICS_HZ


def _flight(model, mount, walking):
    solver = newton.solvers.SolverXPBD(model, iterations=5, enable_restitution=True)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state, nxt, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    wp.to_torch(state.body_qd)[0, 0] = -4.
    camera = EgoDepthCamera(model, mount, randomize=False, generator=torch.Generator().manual_seed(88))
    camera.detector = lambda z: (z.clone(), torch.ones(len(z), dtype=torch.bool))
    if walking:
        camera.enable_people(torch.zeros(1, 3), 88)
        camera.people.walking = True
    camera.reset(0., torch.tensor([0]))
    if walking:
        camera.people.layout.zero_()
        camera.people.layout[0, 0] = torch.tensor([2.1, 0., 1.45, .1, .9, 0.])
    pose = torch.tensor([[0., 0., .8, 0., 0., 0., 1.]])
    trajectory, images = [], []
    for tick in range(PHYSICS_HZ // 2 + 1):
        if tick:
            state.clear_forces()
            pipeline.collide(state, contacts)
            solver.step(state, nxt, control, contacts, 1. / PHYSICS_HZ)
            state, nxt = nxt, state
        if tick % (PHYSICS_HZ // EGO.hz) == 0:
            images.append(camera.optical_detection(state, pose)[0][0])
        trajectory.append(torch.cat((wp.to_torch(state.body_q), wp.to_torch(state.body_qd)), 1)[0])
    return torch.stack(trajectory), torch.stack(images)


def test_moving_person_can_occlude_without_deflecting_the_ball(tmp_path):
    mount = tmp_path / "camera.json"
    mount.write_text('{"translation_m":[0,0,0],"rotation_xyz_deg":[0,0,0]}')
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        builder.begin_world()
        builder.add_shape_box(body=-1, xform=wp.transform(wp.vec3(0., 0., -.05), wp.quat_identity()),
                              hx=8., hy=8., hz=.05)
        pose = wp.transform(wp.vec3(4., 0., .8), wp.quat_identity())
        builder.add_shape_sphere(body=builder.add_body(xform=pose), radius=BALL.radius)
        builder.end_world()
        model = builder.finalize(device="cpu")
        clear, exposed = _flight(model, mount, False)
        walkers, hidden = _flight(model, mount, True)
    assert clear.isfinite().all()
    assert clear[-1, 0] < 2.5 and clear[:, 2].min() < BALL.radius + .005
    # The central pixel starts on the surface of the ball before overlay.
    v, u = EGO.height // 2, EGO.width // 2
    assert abs(float(exposed[0, v, u]) - (4. - BALL.radius)) < .005
    assert 0. < hidden[0, v, u] < exposed[0, v, u] - .5
    assert (exposed != hidden).flatten(1).any(1).all()
    # Check all 13 pose/twist components after every tick, including captures.
    assert torch.equal(clear.view(torch.uint8), walkers.view(torch.uint8))
