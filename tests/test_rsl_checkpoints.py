import json
import os
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from shoumen.rsl_checkpoints import DEFAULT_SAVE_INTERVAL, discard_uncheckpointed_metrics, scheduled_save, stop_at_update_boundary


class CheckpointCadenceTests(unittest.TestCase):
    def test_restarted_run_keeps_global_boundaries(self):
        saves = [i for i in range(2859, 3251)
                 if scheduled_save([SimpleNamespace(updates=i)], 0, DEFAULT_SAVE_INTERVAL)]
        self.assertEqual(saves, [3000, 3250])

    def test_first_interrupt_finishes_round_then_restores_handler(self):
        previous = signal.getsignal(signal.SIGINT)
        with stop_at_update_boundary() as stopping:
            self.assertFalse(stopping())
            os.kill(os.getpid(), signal.SIGINT)
            self.assertTrue(stopping())
        self.assertEqual(signal.getsignal(signal.SIGINT), previous)

    def test_resume_discards_only_speculative_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "jump.jsonl"
            rows = [dict(skill_id=3, seed=43, updates=i) for i in range(249, 254)]
            lines = [json.dumps(row) + "\n" for row in rows]
            path.write_text("".join(lines) + '{"skill_id":')
            discard_uncheckpointed_metrics(path, rows[1])
            self.assertEqual(path.read_text(), "".join(lines[:2]))
            discard_uncheckpointed_metrics(path, rows[1])
            self.assertEqual(path.read_text(), "".join(lines[:2]))
            with self.assertRaisesRegex(ValueError, "different training run"):
                discard_uncheckpointed_metrics(path, {**rows[1], "seed": 99})

    def test_video_request_cannot_mutate_an_unlabeled_legacy_run(self):
        from shoumen import rsl_runner
        from shoumen.learning.imitation import VIDEO_ACTION_SCALE_RAD, VIDEO_V1

        identity = {"imitation_mode": VIDEO_V1, "imitation_reference_sha256": "a" * 64,
                    "imitation_reward_sha256": "b" * 64, "imitation_controller_sha256": "c" * 64,
                    "imitation_action_scale_rad": list(VIDEO_ACTION_SCALE_RAD)}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            run = output / "run.json"
            options = json.dumps({"trainer": rsl_runner.TRAINER})
            run.write_text(options)
            pending = output / ".pending"
            pending.mkdir()
            (pending / "jump.pt").write_bytes(b"interrupted-save")
            with patch.object(rsl_runner, "imitation_identity", return_value=identity):
                with self.assertRaisesRegex(ValueError, "saved legacy, requested video_v1"):
                    rsl_runner._train_locked(
                        (3,), output, None, resume_from=None, total_updates=2, steps_per_skill=None,
                        num_envs=1, horizon=24, device="cpu", seed=None, skill_seeds=None, nominal=None, urdf=None,
                        milestone_base=None, milestone_every=None, env_factory=None, view_skill=None,
                        agent_cfg=None, physics="newton", imitation_mode=VIDEO_V1,
                    )
            self.assertEqual(run.read_text(), options)
            self.assertEqual((pending / "jump.pt").read_bytes(), b"interrupted-save")


if __name__ == "__main__":
    unittest.main()
