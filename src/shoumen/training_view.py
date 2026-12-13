"""Publish live CUDA world poses to local Isaac Sim viewers on request."""

import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, time_ns

import numpy as np

from shoumen.learning.motion import SKILL_NAMES


def open_training_view(stack, output, view_skill):
    """Start the Kit client after the publisher is ready; stop it when the trainer exits."""
    from shoumen.kit_process import _finish_viewer

    selector = ["--all-envs"] if view_skill == "all" else ["--skill", view_skill]
    process = subprocess.Popen([sys.executable, "-m", "shoumen.train_view", "--run", str(output), *selector],
                               start_new_session=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1",
                                                            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    stack.callback(_finish_viewer, process)
    print("Opening Isaac Sim. Pause the viewport to freeze the picture. "
          "Press Ctrl+C in this terminal to stop training.", flush=True)
    return process


class TrainingViewPublisher:
    def __init__(self, output, asset):
        self.output = Path(output)
        self.viewers = self.output / "viewers"
        self.viewers.mkdir(exist_ok=True)
        self.progress = {}
        self.sessions = []
        self.next_scan = 0.0
        self.next_crowd = 0.0
        self.last_frame = 0
        metadata = self.output / "training_view.json"
        temporary = metadata.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(protocol=1, all_envs=True, producer_pid=os.getpid(),
                                             started_at_ns=time_ns(), urdf=str(asset))))
        temporary.replace(metadata)

    def set_progress(self, progress):
        self.progress = progress

    def _scan(self, skill_slices):
        slices = {SKILL_NAMES[skill]: rows for skill, rows in skill_slices.items()}
        self.sessions = []
        for request in self.viewers.glob("*/request.json"):
            try:
                settings = json.loads(request.read_text())
                pid = settings["pid"]
                if type(pid) is not int or pid <= 0:
                    continue
                os.kill(pid, 0)
                skill, world = "all", None
                if not settings.get("all_envs"):
                    skill = settings["skill"]
                    offset = settings["env_index"]
                    rows = slices[skill]
                    if type(offset) is not int or not 0 <= offset < rows.stop - rows.start:
                        continue
                    world = rows.start + offset
                control = request.parent / "timeline.txt"
                if (request.parent / "poses.npz").exists() and control.is_file() and control.read_text().strip() == "pause":
                    continue
                self.sessions.append((request.parent, skill, world))
            except (OSError, ValueError, TypeError, KeyError):
                # Editors can close or remove their session at any time.
                continue

    def publish_if_requested(self, physics, skill_slices, stage, side, control_frame):
        now = monotonic()
        if now >= self.next_scan:
            self._scan(skill_slices)
            self.next_scan = now + 0.5
        if not self.sessions:
            return
        frame = self.last_frame = max(time_ns(), self.last_frame + 1)
        snapshots = {}
        crowd_due = now >= self.next_crowd
        for directory, skill, world in self.sessions:
            try:
                if world is None and not crowd_due:
                    continue
                if world not in snapshots:
                    names, poses = physics.snapshot_links(world)
                    valid = np.isfinite(poses).all(axis=(-1, -2)) & np.isclose(
                        np.linalg.norm(poses[..., 3:], axis=-1), 1.0, atol=1e-4).all(axis=-1)
                    if world is None:
                        if not valid.all():
                            poses[~valid] = (0, 0, 0, 0, 0, 0, 1)
                        self.next_crowd = now + 0.25
                        snapshots[world] = names, poses, "training", 0, valid
                    else:
                        if not valid:
                            continue
                        snapshots[world] = names, poses, ("wait", "skill", "recover")[int(stage[world])], int(side[world]), valid
                names, poses, phase, sign, valid = snapshots[world]
                if world is None:
                    update = min(item[0] for item in self.progress.values())
                    samples = sum(item[1] for item in self.progress.values())
                else:
                    update, samples = self.progress[skill]
                # Only ever share complete snapshots. A slow viewer reads the newest one.
                temporary = directory / "poses.tmp"
                with temporary.open("wb") as stream:
                    np.savez(stream, poses=poses, names=np.asarray(names), frame=frame,
                             skill=skill, stage=phase, valid=valid,
                             side=sign, checkpoint_steps=samples, update=update,
                             control_frame=control_frame)
                temporary.replace(directory / "poses.npz")
            except OSError:
                # I/O for an optional viewer must not stop PPO.
                continue
