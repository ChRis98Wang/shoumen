"""Exercise substep diagnostics in deterministic CPU fixtures."""

from types import SimpleNamespace

import numpy as np
import torch

from shoumen import eval_diagnostics


def test_substeps_keep_command_clock_axes_and_first_episode(monkeypatch):
    monkeypatch.setattr(eval_diagnostics, "EPISODE_STEPS", 2)
    monkeypatch.setattr(eval_diagnostics, "PHYSICS_HZ", 90)
    n = 12
    pose = torch.zeros(n, 7)
    pose[:, 5:] = 2**-0.5  # Rotate world +Y into base +X.
    data = SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=pose),
                           root_com_vel_w=SimpleNamespace(torch=torch.zeros(n, 6)))
    q = torch.arange(n, dtype=torch.float32)[:, None].repeat(1, 12)
    euler = lambda quat: (torch.zeros(len(quat)), torch.zeros(len(quat)), torch.full((len(quat),), torch.pi / 2))
    body = SimpleNamespace(lower_limits=torch.full((12,), -1.), upper_limits=torch.full((12,), 1.),
                           _euler=euler, _joint_values=lambda: (q, -q), _backend_legs=list(range(12)),
                           robot=SimpleNamespace(data=data))
    body.nonfoot_contact_parts = lambda lanes: torch.full_like(lanes, 4, dtype=torch.uint8)
    core = SimpleNamespace(skill_slices={1: slice(0, 4), 2: slice(4, 8), 3: slice(8, 12)})
    env = SimpleNamespace(body=body, core=core, num_envs=n, device="cpu", physics_dt=1/90)
    recorder = eval_diagnostics.NewtonDiagnostics(env, 1)
    contacts = SimpleNamespace(loaded=torch.zeros(n, 4, dtype=torch.bool),
                               nonfoot_ground=torch.zeros(n, dtype=torch.bool))
    p = torch.zeros(n, 12)
    p[:, 0] = 1.5
    lower_limited = torch.ones_like(p, dtype=torch.bool)
    saturated = ~lower_limited
    saturated[:, 2] = True
    for control in range(2):
        recorder.begin_control(p, 3, body)
        for _ in range(3):
            recorder.command(p.clamp(-1, 1) + control, ~lower_limited, saturated)
            data.root_com_vel_w.torch[:, 1] += 2 / 90
            data.root_com_vel_w.torch[:, 4] = 3
            contacts.loaded[:, 0] = control == 1
            recorder.sample(body, contacts)
    cfg = dict(lane=np.arange(n), start=np.ones(n, dtype=int), initial_yaw_rad=np.full(n, np.pi / 3))
    trace = dict(length=np.full(n, 2), simulation_invalid=np.zeros((n, 2), dtype=bool))
    trace["length"][1] = 1
    trace["simulation_invalid"][5, 1] = True
    result = recorder.finish(cfg, trace)
    np.testing.assert_array_equal(result["lane"], [0, 1, 4, 5, 8, 9])
    np.testing.assert_array_equal(result["length"], [6, 3, 6, 3, 6, 6])
    np.testing.assert_allclose(result["cmd_t"], [0, 3/90])
    np.testing.assert_allclose(result["sample_t"], np.arange(1, 7) / 90)
    np.testing.assert_allclose(result["active_t"], 3 / 90)
    np.testing.assert_allclose(result["q_cmd"][2, :, 0], [1, 2])
    np.testing.assert_allclose(result["q"][2], 4)
    np.testing.assert_allclose(result["qd"][2], -4)
    assert result["limited"][0, :, 0].all() and not result["limited"][0, :, 1:].any()
    assert result["saturated"][0, :, 2].all() and not result["saturated"][0, :, 0].any()
    np.testing.assert_allclose(result["gyro"][0, :, 0], 3, atol=1e-6)
    np.testing.assert_allclose(result["accel"][0, :, 0], 2, atol=1e-6)
    np.testing.assert_allclose(result["accel"][0, :, 1:], 0, atol=1e-6)
    assert result["contacts"][0, 3:, 0].all() and not result["contacts"][1, 3:].any()
    assert not result["q"][3, 3:].any() and not result["q_cmd"][3, 1].any()
    assert (result["nonfoot_parts"][0] == 4).all() and not result["nonfoot_parts"][1, 3:].any()
    assert "torque" not in result
