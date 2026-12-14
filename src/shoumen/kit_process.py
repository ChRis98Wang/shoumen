"""Launch and close Isaac Sim without importing the training framework."""

from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


def native_lab_python(root):
    """Prefer the release-paired Isaac Lab / Sim environment when it is installed."""
    release = Path(root) / ".runtime/isaaclab-3.0-kit"
    if any(release.glob("lib/python*/site-packages/isaacsim-6.2*.dist-info")):
        return release / "bin/python"
    return Path(root) / ".runtime/isaac-sim/bin/python"


def ensure_kit(module, argv, *, python=None):
    """Launch this source checkout or installed package with its paired Kit Python."""
    current = Path(sys.executable).absolute()
    try:
        paired = version("isaaclab") == "3.0.0" and version("isaacsim") == "6.2.0.0"
    except PackageNotFoundError:
        paired = False
    requested = python or os.environ.get("SHOUMEN_ISAACSIM_PYTHON")
    kit = current if paired else native_lab_python(Path(__file__).resolve().parents[2])
    if requested:
        kit = Path(requested).expanduser().absolute()
    if not kit.is_file() or (kit == current and not paired):
        raise ValueError("Select an Isaac Lab 3.0.0 / Isaac Sim 6.2.0.0 Python via SHOUMEN_ISAACSIM_PYTHON")
    if kit != current:
        env = _kit_environment()
        # Do not silently pick up another editable checkout installed in Kit.
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        os.execve(str(kit), [str(kit), "-u", "-m", module, *argv], env)


def _kit_python(option):
    if option is not None:
        executable = Path(option).expanduser().absolute()
    elif os.environ.get("SHOUMEN_ISAACSIM_PYTHON"):
        executable = Path(os.environ["SHOUMEN_ISAACSIM_PYTHON"]).expanduser().absolute()
    elif (Path.cwd() / ".runtime/isaac-sim/bin/python").is_file():
        executable = Path.cwd() / ".runtime/isaac-sim/bin/python"
    elif shutil.which("isaacsim"):
        executable = Path(shutil.which("isaacsim")).parent / "python"
    else:
        executable = Path(sys.executable)
    # Keep the venv path as invoked. Resolving a python symlink loses its installed Kit.
    env = _kit_environment()
    check = subprocess.run([str(executable), "-c",
                            "from importlib.metadata import PackageNotFoundError, version; print(version('isaacsim'))"],
                           env=env, capture_output=True, text=True, check=False)
    if check.returncode:
        raise RuntimeError(f"Isaac Sim was not found in {executable}. Set --kit-python to its Python executable.")
    print(f"Isaac Sim {check.stdout.strip()} · {executable}", flush=True)
    return executable


def _kit_environment():
    env = os.environ.copy()
    for key in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"):
        env.pop(key, None)
    # Native Newton can explicitly run on CPU; Kit requires a visible graphics device.
    if env.get("CUDA_VISIBLE_DEVICES") == "":
        env.pop("CUDA_VISIBLE_DEVICES")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _finish_viewer(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _confirm_kit_start(app, headless, physics):
    import carb.settings

    if not app.is_running():
        raise RuntimeError("Isaac Sim Kit exited during startup")
    has_gui = carb.settings.get_settings().get_as_bool("/isaaclab/has_gui")
    if has_gui == headless:
        mode = "headless" if headless else "GUI"
        raise RuntimeError(f"Isaac Sim failed to enter the requested {mode} mode")
    if headless:
        print(f"Isaac Sim Kit ready in headless mode · {physics}", flush=True)
    else:
        from omni.kit.viewport.utility import get_active_viewport

        if get_active_viewport() is None:
            raise RuntimeError("Isaac Sim opened without an active viewport. Check the display and Kit startup log.")
        print(f"Isaac Sim Kit GUI ready with an active viewport · {physics}", flush=True)


@contextmanager
def _newton_viewport_label(enabled):
    """Isaac Lab 3.0 labels every Newton solver MJWarp. Scope the correction to this Kit session."""
    if not enabled:
        yield
        return
    from isaaclab_visualizers.kit import kit_visualizer

    labels = getattr(kit_visualizer, "_BACKEND_DISPLAY_NAMES", {})
    previous = labels.get("newton")
    if previous != "Newton MJWarp":
        yield
        return
    labels["newton"] = "Newton XPBD"
    try:
        yield
    finally:
        labels["newton"] = previous


@contextmanager
def open_native_kit(device, headless, *, num_envs=1, physics="physx", kit_args=""):
    """Start Kit before importing any environment assets that bind USD libraries."""
    if physics not in ("newton", "physx"):
        raise ValueError(f"Unsupported native Kit physics backend {physics!r}")
    if not headless:
        if os.environ.get("HEADLESS") == "1":
            raise RuntimeError("Isaac Sim GUI conflicts with HEADLESS=1. Unset HEADLESS and rerun the command.")
        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
            raise RuntimeError("Isaac Sim GUI requires DISPLAY. Launch from a terminal on your graphical desktop.")

    try:
        import isaacsim  # noqa: F401  # Registers Kit and USD modules.
    except SystemExit as exc:
        if "EULA not accepted" not in str(exc):
            raise
        raise SystemExit("Isaac Sim requires acceptance of NVIDIA's Omniverse license. "
                         "Accept it from an interactive terminal, or set OMNI_KIT_ACCEPT_EULA=YES "
                         "if you have already accepted it.") from None

    options = dict(headless=headless, visualizer=[] if headless else ["kit"], device=device)
    if version("isaaclab") == "3.0.0":
        from isaaclab.app import launch_simulation
        from isaaclab.sim import SimulationCfg

        if physics == "newton":
            from isaaclab_newton.physics import NewtonCfg, XPBDSolverCfg

            backend = NewtonCfg(solver_cfg=XPBDSolverCfg(iterations=35, enable_restitution=True), num_substeps=1)
        else:
            from isaaclab_physx.physics import PhysxCfg

            backend = PhysxCfg()

        # With headless Newton, the standard launcher can otherwise choose a
        # kitless runtime even though this entry point needs the Kit application.
        with launch_simulation(SimulationCfg(device=device, physics=backend),
                               {**options, "require_kit": True, "kit_args": kit_args}):
            import omni.kit.app

            app = omni.kit.app.get_app()
            _confirm_kit_start(app, headless, physics)
            with _newton_viewport_label(not headless and physics == "newton"):
                yield app
    else:
        if physics == "newton":
            raise RuntimeError("Native Newton training requires the Isaac Lab 3.0 and Isaac Sim 6.2 Kit release.")
        # The local Sim 6.0 checkout also has a standalone USD installed.
        # Launching first gives its Python and shared-library paths to Kit.
        from isaaclab.app import AppLauncher

        app = AppLauncher({**options, "max_visible_envs": num_envs}).app
        import carb.settings
        from isaaclab.app.settings_manager import get_settings_manager

        carb.settings.get_settings().set_bool("/isaaclab/has_gui", not headless)
        get_settings_manager().set("/isaaclab/has_gui", not headless)
        status = 0
        try:
            _confirm_kit_start(app, headless, physics)
            yield app
        except Exception:
            status = 1
            traceback.print_exc()
            raise
        finally:
            app.close(wait_for_replicator=False, exit_code=status)
