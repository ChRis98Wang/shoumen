"""Launch the Planner with Kit or a headless, preconverted T1 on CPU."""

from contextlib import contextmanager
import shutil
from tempfile import TemporaryDirectory

from shoumen.planner_modes import PRIVILEGED_BALL


@contextmanager
def planner_session(device, headless, num_envs, usd_cache=None, *, task_id=None):
    if usd_cache is None:
        from shoumen.kit_process import open_native_kit

        with open_native_kit(device, headless, num_envs=num_envs, physics="newton") as app:
            from isaaclab.cli import load_external_tasks
            load_external_tasks()
            yield app, None
        return

    # A preconverted robot lets Newton run without starting the Kit graphics
    # application. Isaac Lab validates the conversion hash in a private copy.
    if device != "cpu" or not headless:
        raise ValueError("Cached USD smoke checks require a headless CPU simulation")
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import parse_env_cfg
    from shoumen.planner_run import planner_task

    class HeadlessSession:
        @staticmethod
        def is_running():
            return True

    cfg = parse_env_cfg(task_id or planner_task(PRIVILEGED_BALL), device="cpu", num_envs=num_envs, use_fabric=False)
    with TemporaryDirectory(prefix="shoumen-usd-") as cache:
        shutil.copytree(usd_cache, cache, dirs_exist_ok=True)
        cfg.scene.robot.spawn.usd_dir = cache
        cfg.scene.robot.spawn.force_usd_conversion = False
        with launch_simulation(cfg.sim, dict(headless=True, visualizer=[], device="cpu")):
            yield HeadlessSession(), cfg
