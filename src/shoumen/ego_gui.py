"""Read-only Newton desktop viewer for the 50 Hz first-shot evaluation."""

from importlib import import_module
import os
import sys
import time

import numpy as np

from shoumen.ego_score import SKILLS
from shoumen.learning.goal_curve import CURVE_PROFILE
from shoumen.soccer.shooting import GOAL_HEIGHT, GOAL_WIDTH
from shoumen.timing import CONTROL_HZ, KEY_STEPS


def check_desktop():
    """Reject a missing desktop before a long run creates its output directory."""
    from shoumen.lab_runtime import is_lab31

    if not is_lab31():
        raise SystemExit("play --gui requires the Isaac Lab 3.1 Newton environment")
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        raise SystemExit("play --gui needs an X11/XWayland desktop. Run from a desktop terminal or use --no-gui.")
    try:
        import_module("pyglet")
        import_module("imgui_bundle")
        getattr(import_module("newton.viewer"), "ViewerGL")
    except (ImportError, AttributeError, OSError) as exc:
        raise SystemExit(f"Check Newton ViewerGL, pyglet, imgui-bundle and OpenGL in {sys.executable}: {exc}") from exc


def _status(row):
    """One small host transfer per control. Front ticks latch first touch for each foot."""
    import torch

    left, right = row["front"].unbind(dim=1)
    return torch.stack((row["skill"], left, right, row["goal"], row["fell"], row["invalid"], row["held"],
                        row["support"], row["frame"] + 1 - row["start"],
                        (row["feet"][:, :, 2].mean(1) * 1000).round().long(),
                        (row["key_z"] * 1000).round().long()),
                       dim=1).cpu().numpy()


def _kit_colors(shirt, skin):
    shorts, shoes = (.035, .052, .105), (.93, .93, .84)
    return [skin, skin, shirt] + [shirt, skin, shorts, shorts, shoes] * 2


class WalkerOverlay:
    """Instance the same ellipsoids used by the ToF renderer on the visible pitch only."""

    MESH = "/keeper/walker_unit_sphere"
    BATCH = "/keeper/walkers"
    COLORS = np.array([_kit_colors((.04, .34, .91), (.78, .44, .25)),
                       _kit_colors((.95, .16, .055), (.50, .23, .14))], dtype=np.float32)

    def __init__(self, layout, origins):
        import torch

        # The live scene re-samples individual lanes on reset. Keep this shot's
        # layout and pitch translations independent of those mutable buffers.
        values = np.array(layout, dtype=np.float32, copy=True)
        if values.shape != (len(origins), 2, 6) or not np.isfinite(values).all():
            raise ValueError("Expected finite walker layout [pitches,2,6]")
        self.origins = np.array(origins, dtype=np.float32, copy=True)
        self.layout = torch.from_numpy(values)
        self.active = values[..., 0] > 0.
        self.ready = False

    def draw(self, win, wp, lane, frame):
        from newton import Mesh
        from shoumen.perception.walkers import parts

        active = self.active[lane]
        if not active.any():
            # Out-of-model instances can persist when changing views.
            if self.ready:
                win.log_instances(self.BATCH, self.MESH, None, None, None, None, hidden=True)
            return

        def array(values, dtype):
            return wp.array(np.ascontiguousarray(values), dtype=dtype, device=win.device)

        if not self.ready:
            sphere = Mesh.create_sphere(num_latitudes=18, num_longitudes=24,
                                        compute_uvs=False, compute_inertia=False)
            win.log_mesh(self.MESH, array(sphere.vertices, wp.vec3), array(sphere.indices, wp.int32),
                         normals=array(sphere.normals, wp.vec3), hidden=True)
            self.ready = True

        # Seek, pause and replay use recorded simulation time, never wall time.
        pose = parts(self.layout[lane:lane + 1], frame / CONTROL_HZ)[0].numpy()[active].reshape(-1, 10)
        xyz = pose[:, :3] + self.origins[lane]
        xforms = np.concatenate((xyz, pose[:, 6:]), axis=1)
        win.log_instances(self.BATCH, self.MESH, array(xforms, wp.transform), array(pose[:, 3:6], wp.vec3),
                          array(self.COLORS[active].reshape(-1, 3), wp.vec3), None)


class KeeperWindow:
    """The viewer owns its state and playback clock. It never steps the solver or applies picks."""

    def __init__(self, model, origins, lane, speed):
        import warp as wp
        from newton.viewer import ViewerGL

        self.wp = wp
        self.origins = origins
        self.lane = self.requested = lane
        self.auto_next = True
        self.speed = speed
        self.wide = True
        self.reframe = True
        self.seek = 0
        self.complete = False
        self.frame = 0
        self.due = 0.0
        self.poses = []
        self.status = []
        self.last = np.full(len(origins), -1, dtype=int)
        self.walkers = None
        self.display = model.state()
        try:
            # The display GPU may differ from the CUDA device running Isaac Lab.
            self.window = ViewerGL(width=1440, height=864, headless=False, legacy_gui=True,
                                   enable_cuda_interop=ViewerGL.CudaInterop.NONE)
        except Exception as exc:
            raise RuntimeError(f"Cannot open the Newton window. Check DISPLAY and OpenGL, "
                               f"or pass --no-gui. {exc}") from exc
        try:
            self.window.renderer.set_title("T1 Keeper  |  Egocentric Planner")
            self.window.set_model(model)
            # Lab has already translated the pitches into their own world frames.
            self.window.set_world_offsets((0.0, 0.0, 0.0))
            self.window.set_visible_worlds([lane], reflow=False)
            self.window.show_static = True
            self.window.register_ui_callback(self._panel, position="panel")
        except BaseException:
            self.close()
            raise

    @property
    def running(self):
        return self.window.is_running()

    def close(self):
        self.window.close()

    def set_walkers(self, layout):
        self.walkers = WalkerOverlay(layout, self.origins)
        self.reframe = True

    def record(self, state, row=None):
        # A_controls contains only the root, ball and feet. Snapshot all links
        # before Newton swaps/reuses the physics buffers, including at t = 0.
        stats = np.zeros((len(self.origins), 7), dtype=int) if row is None else _status(row)
        terminal = np.any(stats[:, 3:6] != 0, axis=1)
        first = terminal & (self.last < 0)
        self.last[first] = len(self.poses)
        self.poses.append(self.wp.clone(state.body_q))
        self.status.append(stats)
        self.pump()

    def _panel(self, ui):
        status = self.status[self.frame][self.lane]
        skill, left, right, goal, fell, invalid, held = status[:7]
        ui.text(f"T1 Keeper   |   Pitch {self.lane:03d}   |   {self.frame / CONTROL_HZ:.2f} s")
        ui.text(f"Opening {GOAL_WIDTH:.2f} x {GOAL_HEIGHT:.2f} m   |   {CURVE_PROFILE}")
        ui.text(f"{SKILLS[int(skill)].upper()}   |   {'Replay' if self.complete else 'Recording'}")
        if len(status) >= 11 and not invalid:
            support, age, front_mm, target_mm = status[7:11]
            rear = ("none", "left", "right", "both")[(int(support) >> 2) & 3]
            ui.text(f"Rear support   {rear}   |   {'Airborne' if not support else 'Grounded'}")
            ui.text(f"Front midpoint   {front_mm / 1000:.3f} m")
            if skill:
                key = (int(age) - KEY_STEPS[int(skill)]) * 1000 // CONTROL_HZ
                ui.text(f"Key target   {target_mm / 1000:.3f} m   |   Time from key {key:+d} ms")
        ui.text(f"Front touch   L {'yes' if left else '-'}   R {'yes' if right else '-'}")
        if self.walkers is not None:
            ui.text(f"ToF walkers   {self.walkers.active[self.lane].sum()}   |   No collisions")
        if invalid or fell or goal or held:
            ui.text("Invalid frame" if invalid else "Fall" if fell else "Goal" if goal else "Held")
        if ui.button("Prev"):
            self.requested = (self.lane - 1) % len(self.origins)
        ui.same_line()
        if ui.button("Next"):
            self.requested = (self.lane + 1) % len(self.origins)
        ui.same_line()
        if ui.button("Replay"):
            self.seek = 0
        _, self.auto_next = ui.checkbox("Auto next", self.auto_next)
        last = self.last[self.lane]
        end = int(last) if last >= 0 else len(self.poses) - 1
        if end > 0:
            changed, frame = ui.slider_int("Frame", self.frame, 0, end)
            if changed:
                self.seek = frame
        if ui.button("Zoom keeper" if self.wide else "Full pitch"):
            self.wide = not self.wide
            self.reframe = True
        ui.same_line()
        if ui.button("Center"):
            self.reframe = True
        _, self.speed = ui.slider_float("Speed", self.speed, 0.1, 1.0, "%.2fx")
        ui.text("Space: pause    .: step    Esc: exit")
        ui.separator()

    def _camera(self):
        origin = self.wp.vec3(*self.origins[self.lane])
        eye, target = (((3.3, -4.6, 1.9), (1.75, 0.0, 0.52)) if self.wide
                       else ((2.45, -1.95, 1.1), (0.45, 0.0, 0.43)))
        if self.wide and self.walkers is not None:
            eye, target = (3.4, -7., 2.15), (2.35, 0., .7)
        self.window.set_camera(origin + self.wp.vec3(*eye))
        self.window.camera.look_at(origin + self.wp.vec3(*target))
        self.reframe = False

    def pump(self):
        """Advance at most once per call. Slow motion and pause affect only the display."""
        now = time.monotonic()
        if now < self.due or not self.running:
            return
        win = self.window
        advance = win.should_step()
        # A manual replay, seek or pitch choice takes priority even on the last
        # frame. The growing tip of an unfinished recording is not an endpoint.
        if advance and self.seek is None and self.requested == self.lane:
            last = self.last[self.lane]
            if self.frame == last or (self.complete and self.frame == len(self.poses) - 1):
                if self.auto_next:
                    self.requested = (self.lane + 1) % len(self.origins)
                self.seek = 0
            elif self.frame + 1 < len(self.poses):
                self.frame += 1

        if self.requested != self.lane:
            self.lane = self.requested
            win.set_visible_worlds([self.lane], reflow=False)
            self.reframe = True
            self.seek = 0
        if self.reframe:
            self._camera()
        if self.seek is not None:
            self.frame = self.seek
            self.seek = None

        # Do not submit a nonfinite transform from an invalid terminal tick to GL.
        source = self.frame - 1 if self.status[self.frame][self.lane, 5] else self.frame
        self.wp.copy(self.display.body_q, self.poses[source])
        win.begin_frame(self.frame / CONTROL_HZ)
        win.log_state(self.display)
        if self.walkers is not None:
            self.walkers.draw(win, self.wp, self.lane, source)
        win.end_frame()  # also pumps input and close events while paused
        self.due = now + 1.0 / (CONTROL_HZ * self.speed if advance else CONTROL_HZ)

    def review(self):
        """Continue after the archives are complete until the user closes the window."""
        while self.running:
            time.sleep(max(0.0, self.due - time.monotonic()))
            self.pump()
