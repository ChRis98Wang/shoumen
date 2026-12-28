"""Desktop playback tests with no CUDA device, simulation, or graphical display."""

from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from shoumen import ego_gui
from shoumen.perception.walkers import parts


ROOT = Path(__file__).resolve().parents[1]


class PlayArgs(unittest.TestCase):
    def setUp(self):
        self.parse = runpy.run_path(str(ROOT / "scripts/ego_planner.py"))["parse_args"]
        self.args = ["play", "--checkpoint", __file__, "--out-dir", "unused", "--seed", "202612220"]

    def test_headless_by_default_and_gui_does_not_change_fixture(self):
        old = self.parse(self.args)
        self.assertFalse(old.gui)
        new = self.parse(self.args + ["--gui", "--gui-env", "255", "--gui-speed", "0.25"])
        self.assertEqual((new.gui, new.gui_env, new.gui_speed), (True, 255, 0.25))
        for name in ("num_envs", "tof_batch", "steps", "seed", "tof_profile", "checkpoint"):
            self.assertEqual(getattr(old, name), getattr(new, name))
        self.assertFalse(self.parse(self.args + ["--gui", "--no-gui"]).gui)

    def test_gui_only_options_are_bounded_and_do_not_apply_to_training(self):
        with redirect_stderr(io.StringIO()):
            for args in (["train", "--gui"], self.args + ["--gui-env", "1"],
                         self.args + ["--gui", "--gui-speed", "nan"],
                         self.args + ["--gui", "--gui-env", "-1"], self.args + ["--gui", "--gui-env", "256"]):
                with self.subTest(argv=args), self.assertRaises(SystemExit):
                    self.parse(args)

    def test_shell_play_opens_gui_and_forwards_paths(self):
        result = subprocess.run(["bash", str(ROOT / "scripts/ego_lab31.sh"), "play", "--out-dir", "my run"],
                                env={**os.environ, "SHOUMEN_LAB31_PYTHON": "/bin/echo"},
                                text=True, capture_output=True, check=True)
        self.assertIn("scripts/ego_planner.py play --gui --out-dir my run", result.stdout)

    def test_desktop_check_does_not_silently_launch_headless(self):
        with patch("shoumen.lab_runtime.is_lab31", return_value=True), patch("sys.platform", "linux"), \
                patch.dict(os.environ, DISPLAY=""), self.assertRaisesRegex(SystemExit, "desktop"):
            ego_gui.check_desktop()


class ViewerTest(unittest.TestCase):
    def setUp(self):
        self.win = Mock()
        self.win.is_running.return_value = True
        self.win.should_step.return_value = True
        gl = Mock(return_value=self.win)
        wp = SimpleNamespace(vec3=lambda *args: np.array(args), clone=np.copy, copy=np.copyto)
        modules = {"newton.viewer": SimpleNamespace(ViewerGL=gl), "warp": wp}
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.object(ego_gui, "_status", side_effect=lambda row: row))
        self.clock = self.enterContext(patch.object(ego_gui.time, "monotonic", return_value=1.0))
        self.live = SimpleNamespace(body_q=np.zeros((4, 7)))
        model = SimpleNamespace(state=lambda: SimpleNamespace(body_q=np.zeros_like(self.live.body_q)))
        self.gui = ego_gui.KeeperWindow(model, [(10, 0, 0), (-22, 0, 0)], 0, 1.0)
        self.addCleanup(self.gui.close)
        self.gui.record(self.live)

    def tick(self, event=None):
        self.clock.return_value += 0.03
        stats = np.zeros((2, 7), dtype=int)
        if event is not None:
            stats[0, event] = 1
        self.live.body_q += 1
        self.gui.record(self.live, stats)

    def test_first_shot_stops_before_auto_reset_and_review_does_not_write_live_state(self):
        self.tick()
        self.tick(3)  # goal on pitch 0
        self.assertEqual(self.gui.frame, 2)
        self.tick()
        self.assertEqual((self.gui.lane, self.gui.frame), (1, 0))
        self.win.set_visible_worlds.assert_called_with([1], reflow=False)
        np.testing.assert_array_equal(self.gui.display.body_q, 0)
        np.testing.assert_array_equal(self.live.body_q, 3)
        self.assertEqual(self.gui.last.tolist(), [2, -1])

    def test_cycle_wraps_without_replaying_resets_or_recording_more_poses(self):
        self.tick(3)  # pitch 0 ends here
        self.tick()
        self.tick()  # pitch 1 continues through the full recording
        self.gui.complete = True
        self.gui.requested = 0
        for _ in range(3):
            for lane, end in ((0, 1), (1, 3)):
                for frame in range(end + 1):
                    self.clock.return_value += 0.03
                    self.gui.pump()
                    self.assertEqual((self.gui.lane, self.gui.frame), (lane, frame))
                    np.testing.assert_array_equal(self.gui.display.body_q, frame)
        self.assertEqual(len(self.gui.poses), 4)

    def test_pause_at_terminal_and_manual_replay_take_priority_over_auto_next(self):
        self.tick(4)
        self.win.should_step.return_value = False
        self.tick()
        self.assertEqual((self.gui.lane, self.gui.frame), (0, 1))
        self.win.should_step.return_value = True
        self.gui.seek = 0
        self.tick()
        self.assertEqual((self.gui.lane, self.gui.frame), (0, 0))
        self.tick()
        self.tick()
        self.assertEqual((self.gui.lane, self.gui.frame), (1, 0))

    def test_incomplete_recording_waits_at_latest_frame_until_more_are_available(self):
        self.tick()
        self.clock.return_value += 0.5
        self.gui.pump()
        self.assertEqual((self.gui.lane, self.gui.frame), (0, 1))
        self.tick()
        self.assertEqual((self.gui.lane, self.gui.frame), (0, 2))

    def test_pause_step_camera_and_per_lane_endpoints(self):
        self.win.should_step.return_value = False
        self.tick(4)  # fall
        self.tick()
        self.assertEqual(self.gui.frame, 0)
        self.assertEqual(self.win.end_frame.call_count, 3)
        self.gui.requested = 1
        self.tick()
        self.win.set_visible_worlds.assert_called_with([1], reflow=False)
        self.win.set_world_offsets.assert_called_once_with((0., 0., 0.))
        np.testing.assert_allclose(self.win.camera.look_at.call_args.args[0], [-20.25, 0., 0.52])
        self.win.should_step.return_value = True
        self.tick()
        self.tick()
        self.assertEqual(self.gui.frame, 2)
        self.win.begin_frame.assert_called_with(0.04)
        np.testing.assert_array_equal(self.gui.display.body_q, 2)

    def test_invalid_pose_is_never_submitted_and_close_ends_review(self):
        self.tick(5)
        self.assertEqual(self.gui.last[0], 1)
        np.testing.assert_array_equal(self.gui.display.body_q, 0)
        self.win.is_running.return_value = False
        self.gui.review()
        self.gui.pump()
        self.assertEqual(self.win.end_frame.call_count, 2)

    def test_slow_motion_records_every_frame_even_when_not_yet_due(self):
        self.gui.speed = 0.25
        self.tick()
        self.tick()
        self.assertEqual(len(self.gui.poses), 3)
        self.assertEqual(self.gui.frame, 1)
        self.gui.complete = True
        self.clock.return_value += 0.1
        self.gui.pump()
        self.assertEqual(self.gui.frame, 2)
        self.clock.return_value += 0.1
        self.gui.pump()
        self.assertEqual(self.gui.frame, 0)

    def test_panel_seek_while_paused_and_next_pitch_restarts_at_zero(self):
        ui = Mock()
        ui.checkbox.return_value = (True, False)
        ui.slider_float.return_value = (False, 1.0)
        ui.button.return_value = False
        self.gui._panel(ui)
        ui.text.assert_any_call(f"Opening 1.80 x 1.20 m   |   {ego_gui.CURVE_PROFILE}")
        ui.checkbox.assert_called_once_with("Auto next", True)
        self.tick()
        self.tick(3)
        self.tick()  # Auto next off loops the first shot of the same pitch.
        self.assertEqual((self.gui.lane, self.gui.frame), (0, 0))
        self.win.should_step.return_value = False
        ui.slider_int.return_value = (True, 1)
        self.gui._panel(ui)
        ui.slider_int.assert_called_once_with("Frame", 0, 0, 2)
        self.tick()
        self.assertEqual(self.gui.frame, 1)
        ui.button.side_effect = lambda label: label == "Next"
        self.gui._panel(ui)
        self.tick()
        self.assertEqual((self.gui.lane, self.gui.frame), (1, 0))

    def test_walking_geometry_replay_and_lane_switch_have_no_physics_side_effects(self):
        wp = self.gui.wp
        wp.int32, wp.transform = int, tuple
        wp.array = Mock(side_effect=lambda data, **kwargs: data)
        mesh = SimpleNamespace(vertices=np.eye(3), normals=np.eye(3), indices=np.arange(3))
        self.enterContext(patch.dict(sys.modules, {"newton": SimpleNamespace(
            Mesh=SimpleNamespace(create_sphere=Mock(return_value=mesh)))}))
        layout = np.array([[[2.5, .5, 1.45, .10, .9, .0], [4., -.5, 1.63, .09, -.8, .35]],
                           [[3.2, .2, 1.53, .09, -.9, .7], [0., 0., 0., 0., 0., 0.]]], dtype=np.float32)
        self.gui.set_walkers(layout.copy())

        def check(lane, frame):
            active = layout[lane, :, 0] > 0
            expected = parts(torch.from_numpy(layout), frame / 50.)[lane].numpy()[active].reshape(-1, 10)
            _, _, pose, scale, colors, _ = self.win.log_instances.call_args.args
            np.testing.assert_allclose(pose[:, :3], expected[:, :3] + self.gui.origins[lane], atol=1e-6)
            np.testing.assert_allclose(pose[:, 3:], expected[:, 6:])
            np.testing.assert_allclose(scale, expected[:, 3:6])
            self.assertEqual(colors.shape, scale.shape)
            self.assertIs(wp.array.call_args.kwargs["device"], self.win.device)
            return pose.copy()

        self.tick()
        first = check(0, 1)
        self.tick()
        self.assertFalse(np.array_equal(first, check(0, 2)))
        self.win.should_step.return_value = False
        self.gui.seek = 1
        self.tick()
        np.testing.assert_array_equal(check(0, 1), first)
        self.gui.requested = 1
        self.tick()
        check(1, 0)
        self.win.log_mesh.assert_called_once()
        np.testing.assert_array_equal(self.live.body_q, 4)

    def test_walkers_can_be_hidden_and_legacy_play_does_not_draw_them(self):
        self.win.log_instances.assert_not_called()
        self.win.log_mesh.assert_not_called()
        with self.assertRaisesRegex(ValueError, "walker layout"):
            self.gui.set_walkers(np.zeros((1, 2, 6)))
        self.gui.set_walkers(np.zeros((2, 2, 6)))
        self.gui.walkers.ready = True
        self.enterContext(patch.dict(sys.modules, {"newton": SimpleNamespace(Mesh=Mock())}))
        self.tick()
        self.assertTrue(self.win.log_instances.call_args.kwargs["hidden"])

    def test_review_exit_during_event_pump(self):
        self.gui.complete = True
        self.clock.return_value = 1.5
        self.win.end_frame.side_effect = lambda: setattr(self.win.is_running, "return_value", False)
        self.gui.review()
        self.assertEqual(self.win.end_frame.call_count, 2)
        self.assertFalse(self.gui.running)
