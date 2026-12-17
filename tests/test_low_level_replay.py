"""Check that only received sensors and committed requests reach the 50 Hz Actor."""

import math

import pytest
import torch

from shoumen.assets.t1_joints import STANDING
from shoumen.learning.front_pair import GAP_DEFAULT_M
from shoumen.low_level_replay import KeeperReplay


def _predict(obs):
    return torch.full((1, 12), .3)


def _request(skill=2):
    return [skill, *([.2] * 12), 1.]


@torch.inference_mode()
def test_request_locks_to_first_skill_and_reset_rearms():
    controller = KeeperReplay((_predict,) * 3)
    data = dict(q=STANDING, rpy=(0., 0., math.pi - .05))
    with pytest.raises(ValueError, match="Reset"):
        controller.control(.02, **data)
    controller.reset(0., **data)
    wait = controller.control(.02, **data, request=_request(0))
    assert wait.skill == 0 and wait.age is None
    assert wait.observation[-2].item() == pytest.approx(GAP_DEFAULT_M)
    assert not wait.observation[:16].any()
    assert not wait.observation[16:256].reshape(16, 15)[:, 14].any()
    wait.filtered.fill_(100.)  # A caller must not corrupt the history or filter.
    data["rpy"] = (0., 0., -math.pi + .05)
    first = controller.control(.04, **data, request=_request())
    assert first.skill == 2 and first.age == -10
    assert first.filtered.abs().max() < 3.
    assert first.observation[255].item() == pytest.approx(.1, abs=1e-6)
    assert not first.observation[:3].any()
    first.target.fill_(100.)
    locked = controller.control(.06, **data, request=_request(3))
    assert locked.skill == 2 and locked.age == -9
    assert locked.observation[424:436].abs().max() < 3.
    assert (locked.observation[:15] == first.observation[:15]).all()
    controller.reset(10., **data)
    rearmed = controller.control(10.02, **data, request=_request(3))
    assert rearmed.skill == 3 and rearmed.age == -10
    assert rearmed.observation[255] == 0.
    torch.testing.assert_close(rearmed.observation[424:436], torch.tensor(STANDING))


@pytest.mark.parametrize("invalid", [
    dict(stamp_s=.04), dict(stamp_s=float("nan")), dict(stamp_s=-.02),
    dict(rpy=[float("nan"), 0., 0.]), dict(q=[0.] * 14), dict(request=[0.] * 13),
    dict(request=_request(.5)), dict(request=_request(4)), dict(request=[1, *([1.1] * 13)]),
])
def test_missing_or_invalid_sample_requires_new_reset(invalid):
    controller = KeeperReplay((_predict,) * 3)
    data = dict(q=STANDING, rpy=(0., 0., 0.))
    controller.reset(0., **data)
    with pytest.raises(ValueError):
        controller.control(**(dict(stamp_s=.02, **data) | invalid))
    with pytest.raises(ValueError, match="Reset"):
        controller.control(.02, **data)


@pytest.mark.parametrize("bad", [torch.zeros(12), torch.full((1, 12), float("inf")), torch.full((1, 12), 2.)])
def test_invalid_actor_output_stops_replay(bad):
    controller = KeeperReplay((_predict, lambda obs: bad, _predict))
    data = dict(q=STANDING, rpy=(0., 0., 0.))
    controller.reset(0., **data)
    with pytest.raises(ValueError, match="Actor"):
        controller.control(.02, **data, request=_request())
    with pytest.raises(ValueError, match="Reset"):
        controller.control(.04, **data)
