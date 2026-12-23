"""Release selection and headless runtime for the egocentric Keeper pipeline."""

from contextlib import contextmanager
from functools import lru_cache
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import os
import shlex
import sys


def _installed(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def lab_release(core, extension):
    # The tagged source workspace versions individual packages separately.
    if core == "3.1.0" or (core == "52.2.1" and extension == "21.1.2"):
        return "3.1"
    if core in ("3.0.0", "28.0.0"):
        return "3.0"
    return None


@lru_cache(maxsize=1)
def current_lab():
    return lab_release(_installed("isaaclab"), _installed("isaaclab-newton"))


def is_lab31():
    return current_lab() == "3.1"


def _check_newton_articulation():
    """Resolve the lazy native asset before gym.make creates a pitch or a run."""
    try:
        # Lab 3.1 imports the MJWarp actuator bridge even for XPBD. Package
        # metadata can survive the loss of a compiled extension.
        import_module("mujoco._specs")
    except ImportError as exc:
        cause = exc.__cause__ or exc
        name = getattr(cause, "name", None) or ""
        if name != "mujoco" and not name.startswith("mujoco.") and "mujoco-core" not in str(exc):
            raise  # Unrelated dependencies need their own diagnostics.
        repair = shlex.join(["uv", "pip", "install", "--python", sys.executable, "--reinstall", "--no-deps",
                             "mujoco==4.1.0", "mujoco-core==4.1.0", "mujoco-studio==4.1.0"])
        raise RuntimeError(
            f"Lab 3.1 cannot load the MuJoCo bindings required by Newton Articulation ({cause}). "
            f"Repair this Lab environment using the v3.1.0 lock, then retry:\n{repair}"
        ) from cause
    # Importing the package alone does not resolve actuator_control or its bridge.
    getattr(import_module("isaaclab_newton.assets.articulation"), "Articulation")


def runtime_info():
    """Check dependencies before writing a run or starting predictor collection."""
    release = current_lab()
    required = os.environ.get("SHOUMEN_EGO_LAB")
    if required and required != release:
        raise RuntimeError(f"Requested Lab {required}, found {_installed('isaaclab')} at {sys.executable}. "
                           "Use scripts/setup_ego_lab31.sh and SHOUMEN_LAB31_PYTHON.")
    if release == "3.1":
        for package, expected in (("newton", "1.9.0"), ("warp-lang", "1.20.1")):
            value = _installed(package)
            if value != expected:
                raise RuntimeError(f"Lab 3.1 requires {package} {expected}, found {value} at {sys.executable}")
        from isaaclab.utils.version import standalone_importers_available

        if not standalone_importers_available() or not _installed("physx-usd-schemas"):
            raise RuntimeError("Keeper needs the Lab 3.1 standalone URDF importer and PhysX USD schemas. "
                               "Use scripts/setup_ego_lab31.sh in a separate environment without Isaac Sim.")
        _check_newton_articulation()
        return dict(lab_release=release, runtime="headless-newton", solver="xpbd", camera="SensorCamera/warp",
                    mujoco=_installed("mujoco"), mujoco_core=_installed("mujoco-core"))
    if release == "3.0" and _installed("isaacsim") == "6.2.0.0":
        return dict(lab_release=release, runtime="kit", solver="xpbd", camera="SensorTiledCamera")
    raise RuntimeError(f"Use Isaac Lab 3.1.0 with standalone importers or Lab 3.0.0 with Isaac Sim 6.2.0.0. "
                       f"Found isaaclab={_installed('isaaclab')} and isaacsim={_installed('isaacsim')}.")


def configure_headless(cfg):
    """Resolve an explicit empty visualizer list without replacing XPBD."""
    from isaaclab_newton.physics import NewtonCfg, XPBDSolverCfg
    from shoumen.timing import PHYSICS_HZ

    backend = cfg.sim.physics
    if not isinstance(backend, NewtonCfg) or not isinstance(backend.solver_cfg, XPBDSolverCfg):
        raise ValueError("The Keeper needs Newton XPBD")
    if (cfg.sim.dt != 1 / PHYSICS_HZ or backend.num_substeps != 1 or backend.solver_cfg.iterations != 35
            or not backend.solver_cfg.enable_restitution or cfg.sim.use_newton_actuators):
        raise ValueError("Expected 2 ms XPBD, 35 iterations, restitution and external T1 joint control")
    # The depth camera is constructed only after Newton has cloned the scene.
    backend.load_visual_shapes = True
    cfg.sim.visualizer_cfgs = []
    cfg.sim.default_visualizer_cfg = None
    return cfg


@contextmanager
def open_ego_scene(make_cfg, num_envs):
    """Create the actual task config before a kitless launch or after a legacy Kit launch."""
    runtime_info()
    if is_lab31():
        from isaaclab.app import launch_simulation

        cfg = configure_headless(make_cfg())
        with launch_simulation(cfg, dict(device="cuda:0", visualizer=[])):
            yield cfg, None  # use the initialized SimulationContext.is_running
    else:
        from shoumen.kit_process import open_native_kit

        kit_args = (
            "--/app/settings/persistent=0 --/exts/omni.kit.registry.nucleus/registries/0/enabled=false "
            "--/app/extensions/registryEnabled=false"
        )
        with open_native_kit("cuda:0", True, num_envs=num_envs, physics="newton", kit_args=kit_args) as app:
            yield make_cfg(), app


def verify_probe(directory):
    """Catch silent camera/forecast failures before spending a full training budget."""
    import json

    rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
    if len(rows) != 2 or not (directory / "latest.pt").is_file():
        raise RuntimeError("Expected two completed PPO updates and a saved checkpoint")
    if not all(r["lab31"]["physics_ticks"] > 0 and r["valid_ppo_samples"] > 0 for r in rows):
        raise RuntimeError("No physics or valid PPO samples in the Lab 3.1 probe")
    frozen = rows[0]["first_update_verification"]
    if not (frozen["cnn_frozen_and_unchanged"] and frozen["predictor_frozen_and_unchanged"]):
        raise RuntimeError("Probe needs a frozen CNN and GRU")
    for name in ("visible_fraction", "intercept_prediction_fraction"):
        if not any(r["environment_metrics_mean"][name] > 0 for r in rows):
            raise RuntimeError(f"Probe recorded no {name}. Check ToF geometry, calibration and predictor.")
