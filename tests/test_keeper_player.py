"""The player carries static pose data. Its JavaScript and ball tracks are never used."""

from base64 import b64encode
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts.import_keeper_player import install, read_player
from shoumen.assets.t1_joints import STANDING
from shoumen.learning.keeper_motion import ARCHIVE, PORTABLE, LegacyKeeperTable, _read_portable
from shoumen.learning.motion import SIDESTEP
from shoumen.timing import KEY_STEPS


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
    assert ref.events["sidestep_left"] == (41, 12, 13)
    assert ref.table[SIDESTEP, 0, KEY_STEPS[SIDESTEP], 9] == pytest.approx(.06)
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


def _legacy_table(tmp_path):
    # Build the historical four-field 30 Hz archive, including the old fingerprint convention.
    player = _player(tmp_path)
    source = sha256(player.read_bytes()).hexdigest()
    table = np.zeros((4, 2, 16, 16), dtype="<f4")
    table[..., :12] = STANDING
    table[1:, :, :, 9] = np.arange(16) * .01
    events = [(41, 12, step) for step in (8, 8, 9, 9, 7)]
    digest = sha256(bytes.fromhex(source) + table.tobytes()).hexdigest()
    path = tmp_path / PORTABLE
    path.parent.mkdir()
    np.savez_compressed(path, table=table, events=events, source_sha256=source, fingerprint=digest)
    return path, player


@pytest.mark.parametrize("original", (False, True))
def test_legacy_upgrade_is_explicit_and_keeps_backup(tmp_path, original):
    path, player = _legacy_table(tmp_path)
    data = path.read_bytes()
    with pytest.raises(LegacyKeeperTable, match="--from-30hz"):
        _read_portable(path)
    ref = install(player if original else path, tmp_path, from_30hz=not original)
    assert install(path, tmp_path, from_30hz=True).fingerprint == ref.fingerprint
    assert path.with_name("keeper_30hz.npz").read_bytes() == data
    assert path.with_name("keeper.sha256").read_text() == f"{sha256(path.read_bytes()).hexdigest()}  {PORTABLE}\n"
    assert _read_portable(path).fingerprint == ref.fingerprint
    assert ref.table.shape == (4, 2, 26, 16)
    for skill, previous in enumerate((8, 9, 7), 1):
        assert ref.table[skill, 0, KEY_STEPS[skill], 9] == pytest.approx(.06 if original else .01 * previous)


def test_incompatible_backup_cannot_be_overwritten(tmp_path):
    path, _ = _legacy_table(tmp_path)
    data = path.read_bytes()
    backup = path.with_name("keeper_30hz.npz")
    backup.write_bytes(b"different")
    with pytest.raises(ValueError, match="backup differs"):
        install(path, tmp_path, from_30hz=True)
    assert path.read_bytes() == data
    assert backup.read_bytes() == b"different"
