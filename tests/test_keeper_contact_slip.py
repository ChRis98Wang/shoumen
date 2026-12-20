"""CPU Warp checks for slip at the loaded XPBD surface, independent of actor feedback."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from shoumen.sim.newton_feedback import T1NewtonBody


@pytest.fixture(autouse=True)
def _warp_cache(tmp_path, monkeypatch):
    # Compile in a writable scratch directory even on a read-only workstation.
    wp.init()
    monkeypatch.setattr(wp.config, "kernel_cache_dir", str(tmp_path))


def _wp(data, dtype):
    return wp.array(data, dtype=dtype, device="cpu")


def _scene(pairs, forces, twists, normals=None):
    # Two worlds. Shape zero is Ground. 1..4 = FL, FR, RL, body, 5 = lane 1 FL.
    count = len(pairs)
    contacts = SimpleNamespace(
        rigid_contact_max=count,
        rigid_contact_count=_wp([count], wp.int32),
        rigid_contact_shape0=_wp([pair[0] for pair in pairs], wp.int32),
        rigid_contact_shape1=_wp([pair[1] for pair in pairs], wp.int32),
        force=_wp([(*f, 0, 0, 0) for f in forces], wp.spatial_vector),
        rigid_contact_normal=_wp(normals or [(0, 0, 1)] * count, wp.vec3),
    )
    for name in ("point0", "point1", "offset0", "offset1"):
        setattr(contacts, "rigid_contact_" + name, wp.zeros(count, dtype=wp.vec3, device="cpu"))
    state = SimpleNamespace(
        body_q=_wp([(0, 0, 0, 0, 0, 0, 1)] * 5, wp.transform),
        body_qd=_wp([twists.get(i, (0,) * 6) for i in range(1, 6)], wp.spatial_vector),
    )
    body = T1NewtonBody.__new__(T1NewtonBody)
    body.manager = SimpleNamespace(get_contacts=lambda: contacts, get_state_0=lambda: state)
    body.model = SimpleNamespace(device="cpu", shape_body=_wp([-1, 0, 1, 2, 3, 4], wp.int32),
                                 body_com=wp.zeros(5, dtype=wp.vec3, device="cpu"))
    body._body_lane = _wp([0, 0, 0, 0, 1], wp.int32)
    body._support_bit = _wp([1, 2, 4, 16, 1], wp.int32)
    body._foot_bits = torch.tensor([1, 2, 4, 8], dtype=torch.int32)
    body._contact_bits = wp.zeros(2, dtype=wp.int32, device="cpu")
    body._front_slip = wp.zeros(2, dtype=wp.float32, device="cpu")
    body._ground = _wp([True, False, False, False, False, False], wp.bool)
    samples = []
    body.drive_window = SimpleNamespace(slip=lambda speed: samples.append(speed.clone()))
    return body, contacts, state, samples


def test_slip_includes_surface_offset_and_rotated_com_in_both_shape_orders():
    # Pure rolling at the surface. v_com=(1,0,0), omega=(0,10,0),
    # R_y(pi/2) maps a local 0.1 m +x lever into -z.
    body, contacts, state, samples = _scene(
        [(0, 1), (5, 0)], [(0, 0, -5), (0, 0, 5)],
        {1: (1, 0, 0, 0, 10, 0), 5: (1.25, 0, 0, 0, 10, 0)},
    )
    for i in (0, 4):
        state.body_q.numpy()[i] = (300, 25, 0, 0, np.sqrt(.5), 0, np.sqrt(.5))
        body.model.body_com.numpy()[i] = (0.01, 0, 0)
    contacts.rigid_contact_point1.numpy()[0] = contacts.rigid_contact_point0.numpy()[1] = (0.04, 0, 0)
    contacts.rigid_contact_offset1.numpy()[0] = contacts.rigid_contact_offset0.numpy()[1] = (0.07, 0, 0)
    result = body.contacts()
    assert result.loaded.tolist() == [[True, False, False, False]] * 2
    torch.testing.assert_close(samples[0], torch.tensor([0., .25]), atol=1e-6, rtol=0)
    contacts.rigid_contact_count.zero_()
    assert not body.contacts().loaded.any()
    assert not samples[1].any()  # No stale peak at lift-off.


def test_slip_maximum_only_over_loaded_ground_front_contacts_preserves_contact_bits():
    body, contacts, _, samples = _scene(
        [(1, 0), (0, 2), (3, 0), (0, 4), (5, 0), (1, 3), (5, 1)],
        [(0, 0, 4)] * 4 + [(12, 0, .5), (0, 0, 4), (0, 0, 4)],
        {1: (3, 4, -10, 0, 0, 0), 2: (4, 0, 0, 0, 0, 0), 3: (100, 0, 0, 0, 0, 0),
         4: (200, 0, 0, 0, 0, 0), 5: (30, 0, 0, 0, 0, 0)},
    )
    result = body.contacts()
    assert result.loaded.tolist() == [[True, True, True, False], [True, False, False, False]]
    assert result.self_contact.tolist() == [True, False]
    assert result.nonfoot_ground.tolist() == [True, False]
    torch.testing.assert_close(samples[0], torch.tensor([5., 0.]))
    # Non-training callers need only the original contact classification.
    del body.drive_window, body.manager.get_state_0, contacts.rigid_contact_normal
    for a, b in zip(result, body.contacts()):
        torch.testing.assert_close(a, b)
    assert len(samples) == 1


def test_oblique_contact_projects_away_normal_velocity():
    body, _, _, samples = _scene([(0, 5)], [(0, 6, 8)], {5: (2, 3, 4, 0, 0, 0)}, [(0, .6, .8)])
    body.contacts()
    torch.testing.assert_close(samples[0], torch.tensor([0., 2.]))


def test_scalar_newton_uses_same_slip_kernel_and_clears_streak_after_reset():
    from shoumen.sim.grip_cpu import _ScalarPhysics

    body, contacts, state, samples = _scene([(1, 0)], [(0, 0, 5)], {1: (.3, .4, 0, 0, 0, 0)})
    body.contacts()
    state.joint_qd = _wp([0.] * 12, wp.float32)
    body.model.shape_count, body.model.body_count = 6, 5
    body.manager.get_model = lambda: body.model
    neutral = np.zeros(12)
    initial = SimpleNamespace(q=neutral, rpy=np.zeros(3), toe_positions=np.zeros((2, 3)), base_pose=np.zeros(7))
    robot = SimpleNamespace(base_vel=lambda _: np.zeros(6), feedback=lambda _: initial,
                            leg_qd=list(range(12)), leg_effort_limits=np.full(12, 32.),
                            leg_velocity_limits=np.full(12, 17.8), lower_limits=neutral-1, upper_limits=neutral+1)
    world = SimpleNamespace(robot=robot, manager=body.manager, ground=0, foot_ids={0: 0, 1: 1, 2: 2},
                            stance=neutral, origin=np.zeros(3), axes=np.eye(3), initial=initial, versions={},
                            reset=lambda seed: None, sim=SimpleNamespace(step=lambda render: None), rest_points=None,
                            apply_control=lambda w: setattr(w, "torque", np.full(12, 32.)),
                            observe_physics_tick=lambda w: setattr(w, "loaded", [True, False, False, False]))
    physics = _ScalarPhysics(world)
    target = torch.zeros(1, 12)
    physics.reset()
    for n in (1, 2):
        physics.step(target, 10)
        metrics = physics.drive_window.diagnostics()
        assert physics.drive_window.slip_samples == 10
        assert metrics["grip_front_slip_mps"].item() == pytest.approx(samples[0][0].item())
        assert metrics["grip_torque_streak_ms"].item() == 20 * n
    contacts.rigid_contact_count.zero_()
    physics.reset()
    physics.step(target, 10)
    assert physics.drive_window.diagnostics()["grip_front_slip_mps"].item() == 0
    assert physics.drive_window.diagnostics()["grip_torque_streak_ms"].item() == 20
