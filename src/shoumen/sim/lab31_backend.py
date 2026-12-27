"""Instance-local bridge from Lab 3.1 Newton observables to the frozen Keeper kernels."""

from shoumen.lab_runtime import is_lab31


class _Contacts:
    def __init__(self, contacts, force):
        self._contacts = contacts
        self.force = force

    def __getattr__(self, name):
        return getattr(self._contacts, name)


class _KeeperManager:
    def __init__(self, manager):
        self._manager = manager
        self._owner = object()
        self._view = None

    def __getattr__(self, name):
        return getattr(self._manager, name)

    def request_extended_contact_attribute(self, name):
        if name != "force":
            raise ValueError(f"Unsupported Keeper contact attribute {name}")
        # Request before the first reset so the arrays participate in graph capture.
        self._manager.request_solver_observables("contact_f", owner=self._owner)

    def get_model(self):
        return self._manager.backend.model

    def get_state_0(self):
        return self._manager.backend.state_0

    def get_contacts(self):
        contacts = self._manager.backend.contacts
        outputs = self._manager.get_solver_observables()
        if contacts is None or outputs is None or outputs.contact_f is None or outputs.contacts is not contacts:
            raise RuntimeError("Newton XPBD needs contact_f aligned to the current contact buffer")
        force = outputs.contact_f
        if self._view is None or self._view._contacts is not contacts or self._view.force is not force:
            # Newton appends any soft contacts after all rigid slots.
            if len(force) < contacts.rigid_contact_max:
                raise RuntimeError("Newton contact_f does not cover the rigid contact buffer")
            self._view = _Contacts(contacts, force)
        return self._view


class _KeeperSimulation:
    def __init__(self, sim):
        self._sim = sim
        self.physics_manager = _KeeperManager(sim.backend_manager)

    def __getattr__(self, name):
        return getattr(self._sim, name)

    def clear_instance(self):
        try:
            manager = self.physics_manager
            manager.release_solver_observables(manager._owner)
        finally:
            self._sim.clear_instance()


class KeeperPitchRuntime:
    """Used by both the native predictor collector and the registered Planner."""

    def _configure_backend(self, cfg):
        if is_lab31():
            from isaaclab.visualizers import VisualizerCfg

            # Both historical T1 constructors install a Kit viewer for a
            # missing template. An empty list keeps all visualizers disabled.
            cfg.sim.visualizer_cfgs = []
            cfg.sim.default_visualizer_cfg = VisualizerCfg()
            cfg.sim.physics.load_visual_shapes = True
        super()._configure_backend(cfg)

    def _make_body(self):
        if is_lab31():
            manager = self.sim.physics_manager
            if manager.backend.decimation != 1:
                raise RuntimeError("Expected external T1 control at every Newton physics tick")
            _check_layout(self.robot.root_view, manager.get_model(), self.num_envs)
        return super()._make_body()

    def _setup_scene(self):
        if is_lab31():
            self.sim = _KeeperSimulation(self.sim)
        super()._setup_scene()


def _check_layout(view, model, count):
    """The frozen feedback kernels depend on one uniform T1 layout per pitch."""
    if model.world_count != count or view.count_per_world != 1 or view.count != count:
        raise ValueError("Expected one T1 articulation per Newton world")
    if view.uses_explicit_model_indices:
        import numpy as np

        from shoumen.sim.newton_feedback import _model_indices

        frequency = type(model).AttributeFrequency
        for key in (frequency.BODY, frequency.JOINT):
            rows = view.frequency_layouts[key].get_absolute_indices(count, 1)[:, 0, :]
            if not np.array_equal(rows, _model_indices(view, key)):
                raise ValueError(f"Nonuniform Newton {key} layout is incompatible with T1 feedback")


def rollout_clock(steps, physics_ticks, num_envs, elapsed):
    """Audit the native counter, independent of the policy's transition counters."""
    from shoumen.ego_clock import CONTROLS_PER_STEP
    from shoumen.timing import PHYSICS_STEPS_PER_CONTROL

    expected = steps * CONTROLS_PER_STEP * PHYSICS_STEPS_PER_CONTROL
    if physics_ticks != expected:
        raise RuntimeError(f"Newton advanced {physics_ticks} physics ticks for {steps} decisions, expected {expected}")
    return dict(physics_ticks=physics_ticks, collect_ms=round(elapsed * 1000, 2),
                planner_samples_per_s=round(steps * num_envs / max(elapsed, 1e-9), 1))
