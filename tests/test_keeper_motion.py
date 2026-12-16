"""Test conversion with small deterministic 200 Hz clips, independent of the real dataset."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from shoumen.assets.t1_joints import LEG_JOINTS, STANDING
from shoumen.learning.bezier_metrics import _interception_windows
from shoumen.learning.bezier_reward import KEY_STEPS
from shoumen.learning.imitation import KEEPER_V1
from shoumen.learning.keeper_motion import _sample_poses, read_keeper_archive
from shoumen.learning.motion import DIVE, JUMP, LEG_VELOCITY_LIMIT, SIDESTEP, SKILL_NAMES
from shoumen.timing import ACTION_STEPS, CONTROL_HZ


def _fixture(path, *, bad=None, change=0.0):
    time = np.arange(41) / 200
    names = list(LEG_JOINTS)
    names.insert(9, "RL_FOOT_Joint")
    names.append("RR_FOOT_Joint")
    with ZipFile(path, "w") as stream:
        for clip, name in enumerate(("sidestep_left", "sidestep_right", "dive_left", "dive_right", "jump"), 1):
            if clip == 1 and bad == "missing":
                continue
            q = np.tile(np.insert(STANDING, [9, 12], [100.0, -100.0]), (len(time), 1))
            q[:, 10] = time * clip + change
            xyz = np.column_stack((time + 123.0, time - 888.0, 0.40 + time))
            fields = dict(t=time, joint_names=names[::-1], q=q[:, ::-1], base_xyz=xyz)
            if clip == 5:
                fields.update(base_rpy=np.zeros_like(xyz), intercept_time_s=time[12])
            else:
                feet = np.zeros((len(time), 4, 3))
                ball = np.ones_like(xyz)
                ball[12] = 0
                yaw = 0.03 + time
                fields.update(foot_pos=feet, ball_pos=ball,
                              base_quat_xyzw=np.column_stack((np.zeros((len(time), 2)),
                                                            np.sin(yaw / 2), np.cos(yaw / 2))))
            if clip == 1 and bad == "duplicate":
                fields["joint_names"][0] = LEG_JOINTS[0]
            if clip == 1 and bad == "rate":
                fields["t"] = time * 2
            if clip == 1 and bad == "nan":
                q[4, 3] = np.nan
            if clip == 1 and bad == "limits":
                q[6, 0] = 5
            buf = BytesIO()
            np.savez(buf, **fields)
            stream.writestr(f"motions/{name}.npz", buf.getvalue())


def test_archive_mapping_timing_and_identity(tmp_path):
    path = tmp_path / "motions.zip"
    _fixture(path)
    prior = read_keeper_archive(path)
    assert not prior.table.flags.writeable
    assert prior.table.shape == (4, 2, 26, 16)
    assert KEY_STEPS == (0, 13, 15, 12)
    assert np.isfinite(prior.table).all()
    assert len(prior.events) == 5
    np.testing.assert_allclose(prior.table[0, 0, 0, :12], STANDING)
    np.testing.assert_array_equal(prior.table[JUMP, 0], prior.table[JUMP, 1])
    for skill in (SIDESTEP, DIVE, JUMP):
        step = KEY_STEPS[skill]
        assert _interception_windows(KEEPER_V1)[SKILL_NAMES[skill]]["step"] == step
        for slot in (0, 1):
            frame = prior.table[skill, slot, step]
            expected = np.array(STANDING)
            expected[9] = 0.06 * min(2 * skill - 1 + slot, 5)
            np.testing.assert_allclose(frame[:12], expected)
            np.testing.assert_allclose(frame[12:], [0.06, 0, 0, 0.06 if skill != JUMP else 0], atol=1e-6)
    assert prior.fingerprint == read_keeper_archive(path).fingerprint
    _fixture(path, change=0.001)
    assert prior.fingerprint != read_keeper_archive(path).fingerprint


@pytest.mark.parametrize("bad, message", [("missing", "both"), ("duplicate", "joints"), ("rate", "200 Hz"),
                                           ("nan", "finite"), ("limits", "limit")])
def test_invalid_clip_fails_before_training(tmp_path, bad, message):
    path = tmp_path / "motions.zip"
    _fixture(path, bad=bad)
    with pytest.raises(ValueError, match=message):
        read_keeper_archive(path)


def test_portable_reference_roundtrip_without_training_data(tmp_path, monkeypatch):
    from shoumen.learning import keeper_motion as keeper
    from shoumen.learning.imitation import imitation_identity

    src = tmp_path / keeper.ARCHIVE.name
    monkeypatch.setattr(keeper, "ARCHIVE", src)
    _fixture(src)
    reference = keeper.keeper_reference()
    identity = imitation_identity(KEEPER_V1)
    assert identity["imitation_reference_sha256"] == reference.fingerprint
    packed = keeper.portable_reference(tmp_path, expected=reference.fingerprint)
    with np.load(BytesIO(packed), allow_pickle=False) as arrays:
        assert set(arrays.files) == {"table", "events", "fingerprint", "source_sha256"}
    path = tmp_path / keeper.PORTABLE
    path.parent.mkdir()
    path.write_bytes(packed)
    assert keeper.keeper_reference().fingerprint == reference.fingerprint
    src.unlink()
    restored = keeper.keeper_reference()
    assert not restored.table.flags.writeable
    np.testing.assert_array_equal(restored.table, reference.table)
    assert restored.events == reference.events
    assert restored.source_sha256 == reference.source_sha256
    assert identity == imitation_identity(KEEPER_V1)
    assert keeper.portable_reference(tmp_path) == packed
    with pytest.raises(ValueError, match="fingerprint"):
        keeper.portable_reference(tmp_path, expected="a" * 64)
    _fixture(src, change=0.001)
    with pytest.raises(ValueError, match="Conflicting"):
        imitation_identity(KEEPER_V1)
    path.unlink()
    assert identity != imitation_identity(KEEPER_V1)
    src.unlink()
    with pytest.raises(FileNotFoundError, match="keeper_v1"):
        imitation_identity(KEEPER_V1)


@pytest.mark.parametrize("corrupt", ["table", "events", "fingerprint", "extra"])
def test_rejects_corrupted_portable_reference(tmp_path, corrupt):
    from shoumen.learning import keeper_motion as keeper

    src = tmp_path / keeper.ARCHIVE.name
    _fixture(src)
    with np.load(BytesIO(keeper.portable_reference(tmp_path)), allow_pickle=False) as arrays:
        data = dict(arrays)
    src.unlink()
    if corrupt == "table":
        data["table"][1, 0, KEY_STEPS[SIDESTEP], 0] += 0.01
    elif corrupt == "events":
        data["events"][0, 2] -= 1
    elif corrupt == "fingerprint":
        data["fingerprint"] = "c" * 64
    else:
        data["ball_pos"] = np.ones((4, 3))
    path = tmp_path / keeper.PORTABLE
    path.parent.mkdir()
    np.savez(path, **data)
    with pytest.raises(ValueError, match="Keeper"):
        keeper.portable_reference(tmp_path)


def test_keeper_handoff_rejects_linked_sources(tmp_path):
    from shoumen.learning import keeper_motion as keeper

    src = tmp_path / "private.zip"
    _fixture(src)
    (tmp_path / keeper.ARCHIVE.name).symlink_to(src)
    with pytest.raises(ValueError, match="symbolic"):
        keeper.portable_reference(tmp_path)


def test_retiming_preserves_whole_body_and_exact_interception():
    # Both flanks of the key need more than a single control window to complete.
    poses = np.zeros((ACTION_STEPS + 1, 16))
    poses[:, :12] = STANDING
    step = KEY_STEPS[SIDESTEP]
    poses[step, 1] += 1.
    poses[step, 12] = .20
    result = _sample_poses(poses, 0, step, ACTION_STEPS, step)
    np.testing.assert_array_equal(result[[0, step, -1]], poses[[0, step, -1]])
    speed = np.abs(np.diff(result.astype(np.float32)[:, :12], axis=0)) * CONTROL_HZ
    assert speed.max() <= LEG_VELOCITY_LIMIT
    # The base uses the same clock as the leg. Independent angle clipping breaks this relation.
    np.testing.assert_allclose(result[:, 12], (result[:, 1] - STANDING[1]) * .20, atol=1e-9)


def test_rejects_unreachable_speed_budget():
    poses = np.zeros((ACTION_STEPS + 1, 16))
    poses[::2, 1] = 1.
    with pytest.raises(ValueError, match="speed budget"):
        _sample_poses(poses, 0, KEY_STEPS[JUMP], ACTION_STEPS, KEY_STEPS[JUMP])
