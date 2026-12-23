"""Runtime and contact lifecycle tests independent of the GPU and Kit."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from shoumen import lab_runtime as runtime
from shoumen.sim import lab31_backend as bridge


@pytest.mark.parametrize(("core", "ext", "expected"), [
    ("52.2.1", "21.1.2", "3.1"), ("3.1.0", None, "3.1"),
    ("52.2.1", "1.0", None), ("28.0.0", None, "3.0"), ("3.0.0", None, "3.0"),
    ("3.2.0", None, None),
])
def test_release_numbers(core, ext, expected):
    assert runtime.lab_release(core, ext) == expected


def test_lab31_entry_refuses_old_kit_or_mixed_newton(monkeypatch):
    monkeypatch.setenv("SHOUMEN_EGO_LAB", "3.1")
    monkeypatch.setattr(runtime, "current_lab", lambda: "3.0")
    with pytest.raises(RuntimeError, match="Requested Lab 3.1"):
        runtime.runtime_info()
    monkeypatch.setattr(runtime, "current_lab", lambda: "3.1")
    monkeypatch.setattr(runtime, "_installed", {"newton": "1.6.1"}.get)
    with pytest.raises(RuntimeError, match="newton 1.9.0"):
        runtime.runtime_info()


def test_kitless_uses_actual_config_and_releases_runtime(monkeypatch):
    import isaaclab.app

    events = []
    cfg = object()

    @contextmanager
    def launch(config, options):
        assert config is cfg and options == {"device": "cuda:0", "visualizer": []}
        events.append("launch")
        try:
            yield
        finally:
            events.append("close")

    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch)
    monkeypatch.setattr(runtime, "runtime_info", lambda: {})
    monkeypatch.setattr(runtime, "is_lab31", lambda: True)
    monkeypatch.setattr(runtime, "configure_headless", lambda actual: actual)
    with pytest.raises(ValueError, match="scene failed"):
        with runtime.open_ego_scene(lambda: cfg, 4) as (actual, app):
            assert actual is cfg and app is None
            raise ValueError("scene failed")
    assert events == ["launch", "close"]


def test_contact_forces_follow_live_solver_buffers_and_cleanup(monkeypatch):
    events = []
    contact = SimpleNamespace(rigid_contact_max=3, rigid_contact_count=1)
    outputs = SimpleNamespace(contacts=contact, contact_f=wp.zeros(5, dtype=wp.spatial_vector, device="cpu"))
    manager = SimpleNamespace(
        backend=None, request_solver_observables=lambda kind, owner: events.append((kind, owner)),
        get_solver_observables=lambda: outputs,
        release_solver_observables=lambda owner: events.append(("release", owner)),
    )

    class Scene:
        def _setup_scene(self):
            self.sim.physics_manager.request_extended_contact_attribute("force")

    class Env(bridge.KeeperPitchRuntime, Scene):
        pass

    monkeypatch.setattr(bridge, "is_lab31", lambda: True)
    env = Env()
    env.sim = SimpleNamespace(backend_manager=manager, clear_instance=lambda: events.append("closed"))
    env._setup_scene()
    assert events[0][0] == "contact_f"
    mgr = env.sim.physics_manager
    manager.backend = SimpleNamespace(model=object(), state_0=object(), contacts=contact)
    assert mgr.get_model() is manager.backend.model
    old = mgr.get_state_0()
    view = mgr.get_contacts()
    assert view.force is outputs.contact_f and view.rigid_contact_count == 1
    assert mgr.get_contacts() is view
    # A reset must not reuse a pointer to the previous world.
    manager.backend = SimpleNamespace(model=object(), state_0=object(), contacts=SimpleNamespace(rigid_contact_max=2))
    assert mgr.get_state_0() is not old
    with pytest.raises(RuntimeError, match="aligned"):
        mgr.get_contacts()
    outputs.contacts = manager.backend.contacts
    outputs.contact_f = wp.zeros(2, dtype=wp.spatial_vector, device="cpu")
    assert mgr.get_contacts().force is outputs.contact_f
    assert mgr.get_contacts() is not view
    outputs.contact_f = torch.zeros(1, 6)
    with pytest.raises(RuntimeError, match="cover"):
        mgr.get_contacts()
    outputs.contact_f = None
    with pytest.raises(RuntimeError, match="aligned"):
        mgr.get_contacts()
    env.sim.clear_instance()
    assert events == [("contact_f", events[0][1]), ("release", events[0][1]), "closed"]


def test_native_counter_catches_solver_decimation_drift():
    assert bridge.rollout_clock(16, 800, 2048, 2.) == dict(
        physics_ticks=800, collect_ms=2000., planner_samples_per_s=16384.)
    with pytest.raises(RuntimeError, match="expected 800"):
        bridge.rollout_clock(16, 8000, 2048, 1.)


def test_heterogeneous_worlds_cannot_cross_wire_frozen_feedback():
    import numpy as np

    class Model:
        AttributeFrequency = SimpleNamespace(BODY="body", JOINT="joint")
        world_count = 2

    rows = np.array([[[1, 2]], [[6, 7]]])
    layout = SimpleNamespace(slice=slice(1, 3), offset=0, stride_between_worlds=5,
                             get_absolute_indices=lambda n, m: rows)
    view = SimpleNamespace(count=2, count_per_world=1, uses_explicit_model_indices=True,
                           frequency_layouts={"body": layout, "joint": layout})
    bridge._check_layout(view, Model(), 2)
    with pytest.raises(ValueError, match="one T1"):
        bridge._check_layout(view, Model(), 3)
    rows[-1] += 1
    with pytest.raises(ValueError, match="Nonuniform"):
        bridge._check_layout(view, Model(), 2)


@pytest.mark.parametrize("missing", ["visible_fraction", "intercept_prediction_fraction", None])
def test_probe_rejects_silent_perception_and_partial_runs(tmp_path, missing):
    import json

    metrics = dict(visible_fraction=0.0, intercept_prediction_fraction=0.0)
    row = dict(environment_metrics_mean=metrics, lab31={"physics_ticks": 800}, valid_ppo_samples=2048,
               first_update_verification=dict(cnn_frozen_and_unchanged=True, predictor_frozen_and_unchanged=True))
    log = tmp_path / "metrics.jsonl"
    (tmp_path / "latest.pt").touch()
    log.write_text(json.dumps(row) + "\n")
    with pytest.raises(RuntimeError, match="two completed"):
        runtime.verify_probe(tmp_path)
    metrics.update({k: 0.1 for k in metrics if k != missing})
    with log.open("a") as output:
        print(json.dumps(row), file=output)
    if missing:
        with pytest.raises(RuntimeError, match=missing):
            runtime.verify_probe(tmp_path)
    else:
        runtime.verify_probe(tmp_path)
