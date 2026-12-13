"""Check playback against the learning controller's trajectory and gap schedule."""
from types import SimpleNamespace

import numpy as np
import torch

from shoumen.learning.bezier import bezier
from shoumen.learning.bezier_reward import ACTION_STEPS, KEY_STEPS
from shoumen.learning.front_pair import gap_target_for_phase
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP
from shoumen.play_traces import TraceFrame, native_frames


def test_reference_gap_and_frame():
    for skill in (SIDESTEP, DIVE, JUMP):
        for step in (-1, 0, 2, KEY_STEPS[skill], ACTION_STEPS):
            frame = TraceFrame(np.arange(15.).reshape(5, 3) * .01, np.eye(2, 3), np.pi/2,
                               step, skill, -1, .21, .32)
            replay = TraceFrame.unpack(frame.pack())
            mid, targets = replay.references()
            gap = gap_target_for_phase(skill, step/ACTION_STEPS, .21, initial_gap_m=.32)
            np.testing.assert_allclose(mid, bezier(frame.points, step/ACTION_STEPS)[0])
            np.testing.assert_allclose(targets.mean(0), mid, atol=1.e-8)
            np.testing.assert_allclose(targets[0] - targets[1], [-gap, 0., 0.], atol=1.e-8)
            np.testing.assert_allclose(replay.measured, [.5, .5, 0])


def test_native_separates_worlds_and_legacy_swing_foot():
    body = SimpleNamespace(axes=torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]]),
                           origin=torch.tensor([[5., 4., .1]]))
    core = SimpleNamespace(_points=torch.tensor([[[1., 0., 0.]] * 5]), _frame=torch.tensor([11]),
                           _start=torch.tensor([3]), skill_ids=torch.tensor([SIDESTEP]), _side=torch.tensor([-1]))
    pose = SimpleNamespace(toe_positions=torch.tensor([[[6., 5., .1], [6., 4., .1]]]), rpy=torch.zeros(1, 3))
    frame, = native_frames(SimpleNamespace(core=core, body=body), 1, pose)
    assert frame.step == 8 and frame.references()[1] is None
    np.testing.assert_allclose(frame.references()[0], [5., 5., .1])
    np.testing.assert_allclose(frame.measured, [6., 4., .1])
    pose.toe_positions[0, 1, 0] = float("nan")
    assert native_frames(SimpleNamespace(core=core, body=body), 1, pose) == [None]
