"""The player carries static pose data. Its JavaScript and ball tracks are never used."""

from base64 import b64encode
import json

import numpy as np
import pytest

from scripts.import_keeper_player import install, read_player
from shoumen.assets.t1_joints import STANDING
from shoumen.learning.keeper_motion import ARCHIVE, PORTABLE, _read_portable
from shoumen.learning.motion import SIDESTEP


def _player(tmp_path, *, bad=None, noise=1):
    joints = []
    for leg, start in enumerate((7, 10, 13, 17)):
        pos = [1 if leg < 2 else -1, 1 if leg % 2 == 0 else -1]
        for j in range(4):
            joints.append([leg * 4 + j if j else 0, pos, [0, 1, 0] if j else [1, 0, 0],
                           start + j if j < 3 or leg >= 2 else -1])
    samples = np.zeros((41, 26), dtype="<f4")
    samples[:, 3] = 1
    samples[:, 7:21] = np.insert(STANDING, [9, 12], [noise, -noise])
    samples[:, 17] = np.arange(41) / 200
    samples[:, 21:] = noise
    frames = b64encode(samples).decode()
    takes = [dict(id=name, dt=.005, save=.06, n=41, frames=frames)
             for name in ("jump", "dive_left", "dive_right", "sidestep_left", "sidestep_right")]
    if bad == "order":
        joints[12][3] = 16
    elif bad == "rate":
        takes[0]["dt"] = .01
    elif bad == "time":
        takes[0]["save"] = .063
    elif bad == "duplicate":
        takes[0]["id"] = "dive_left"
    elif bad == "frames":
        takes[0]["frames"] = frames[:-4]
    path = tmp_path / "player.html"
    path.write_text("const model=" + json.dumps(dict(joints=joints, takes=takes)) + ";\nthrow Error()")
    return path


def test_player_install_and_provenance(tmp_path):
    player = _player(tmp_path)
    ref = install(player, tmp_path)
    assert install(player, tmp_path).fingerprint == _read_portable(tmp_path / PORTABLE).fingerprint
    assert ref.events["sidestep_left"] == (41, 12, 8)
    assert ref.table[SIDESTEP, 0, 8, 9] == pytest.approx(.06)
    # The provenance changes, while wheels and annotations cannot change poses.
    other = _player(tmp_path, noise=99)
    assert read_player(other).source_sha256 != ref.source_sha256
    np.testing.assert_array_equal(ref.table, read_player(other).table)
    with pytest.raises(ValueError, match="replace"):
        install(other, tmp_path)
    (tmp_path / ARCHIVE.name).touch()
    with pytest.raises(ValueError, match="archive"):
        install(player, tmp_path)


@pytest.mark.parametrize("bad", ["order", "rate", "time", "duplicate", "frames"])
def test_player_rejects_invalid_before_writing(tmp_path, bad):
    with pytest.raises(ValueError):
        install(_player(tmp_path, bad=bad), tmp_path)
    assert not (tmp_path / PORTABLE).exists()
