"""Move a five-clip test prior through both private transports and restore a run."""

from hashlib import sha256
import json
import tarfile
from zipfile import ZipFile

import pytest
import torch

from scripts import pack_server as server, pack_share as share, restore_share
from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1, imitation_identity
from shoumen.learning.keeper_motion import ARCHIVE, PORTABLE, portable_reference
from shoumen.learning.reward_profiles import FIFTY_HZ, reward_identity
from test_keeper_motion import _fixture


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _trio(directory, update, identity):
    directory.mkdir(parents=True)
    entries = {}
    for skill, name in enumerate(server.SKILLS, start=1):
        entry = dict(checkpoint=f"{name}.pt", seed=40 + skill, updates=update, sample_steps=update * 24)
        entries[name] = entry
        info = dict(identity, **entry, obs_dim=438, trainer="rsl_rl", skill_id=skill, origin={})
        torch.save({"infos": info}, directory / entry["checkpoint"])
    manifest = dict(identity, skills=entries, all_skills_at_update=True, updates=update)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setattr(share, "ROOT", tmp_path)
    monkeypatch.setattr(server, "source_files", lambda root, **kwargs: {})
    monkeypatch.setattr(share, "sources", lambda root: {})
    path = tmp_path / ARCHIVE.name
    _fixture(path)
    monkeypatch.setattr("shoumen.learning.keeper_motion.ARCHIVE", path)
    return {**imitation_identity(KEEPER_V1), **reward_identity(FIFTY_HZ)}


def test_server_keeper_opt_in_and_pinned_checkpoint(tmp_path, source):
    checkpoint = _trio(tmp_path / "low", 3, source)
    for case, options in (("plain", {}), ("first", {"with_keeper": True}), ("snapshot", {"checkpoint": checkpoint})):
        output = tmp_path / f"{case}.tar.gz"
        server.pack(output, **options)
        with tarfile.open(output) as archive:
            archive.extractall(tmp_path / case, filter="data")
        root = tmp_path / case / "shoumen"
        assert not (root / ARCHIVE.name).exists()
        if case == "plain":
            assert not (root / PORTABLE).exists()
        else:
            assert (root / "incoming/keeper.sha256").read_text() == f"{_digest(root / PORTABLE)}  {PORTABLE}\n"
            portable_reference(root, expected=source["imitation_reference_sha256"])
    _fixture(tmp_path / ARCHIVE.name, change=0.001)
    with pytest.raises(ValueError, match="fingerprint"):
        server.pack(tmp_path / "bad.tar.gz", checkpoint=checkpoint)
    assert not (tmp_path / "bad.tar.gz").exists()


@pytest.mark.parametrize("same_trio", [False, True])
def test_keeper_share_and_restore_check_all_links(tmp_path, source, monkeypatch, same_trio):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("<robot/>")
    identity = source
    low = _trio(tmp_path / "training/milestones/update_0000003", 3, identity)
    frozen = low if same_trio else _trio(tmp_path / "planner-skill", 1, identity)
    settings = low.parent.parent / "run.json"
    settings.write_text(json.dumps(dict(identity, urdf_sha256=_digest(urdf))))
    planner, calibration = tmp_path / "latest.pt", tmp_path / "camera.json"
    predictor = tmp_path / "predictor.pt"
    predictor.write_bytes(b"predictor")
    calibration.write_text("{}")
    high = dict(vision_mode="relative-depth", planner_reward="catch_v2", legacy_baseline=False,
                predictor_sha256=_digest(predictor), calibration_sha256=_digest(calibration),
                low_level_sha256={p.stem: _digest(p) for p in frozen.glob("*.pt")})
    torch.save(dict(format="shoumen-planner-ppo-v1", identity=high, updates=1), planner)
    out = tmp_path / "private.zip"
    args = dict(low=low, frozen=frozen, planner=planner, calibration=calibration)
    share.pack(out, **args)
    root = tmp_path / "receiver/shoumen"
    with ZipFile(out) as archive:
        archive.extractall(root.parent)
    assert not (root / ARCHIVE.name).exists()
    assert f"{_digest(root / PORTABLE)}  {PORTABLE}" in (root / "incoming/SHA256SUMS").read_text().splitlines()
    exported = share.read_pt(root / share.PLANNER)
    directory = exported["low_level_directory"]
    assert directory == (server.CHECKPOINT_DIR if same_trio else "incoming/planner/frozen")
    assert exported["identity"]["low_level_sha256"] == {
        name: _digest(root / directory / f"{name}.pt") for name in server.SKILLS
    }
    monkeypatch.setattr(restore_share, "ROOT", root)
    restore_share.restore(root / "new", urdf)
    assert json.loads((root / "new/run.json").read_text())["imitation_mode"] == KEEPER_V1

    def reject_mixed():
        with pytest.raises(ValueError, match="fingerprint|low-level dependency differs"):
            share.pack(out, **args)
        with pytest.raises(ValueError, match="fingerprint"):
            restore_share.restore(root / "mixed", urdf)
        assert not (root / "mixed").exists()

    groups = (low / "jump.pt", root / server.CHECKPOINT_DIR / "jump.pt")
    originals = {file: file.read_bytes() for file in groups}
    for file in groups:
        payload = share.read_pt(file)
        payload["infos"]["imitation_reference_sha256"] = "a" * 64
        torch.save(payload, file)
    reject_mixed()
    for file in groups:
        file.write_bytes(originals[file])
    asset = root / PORTABLE
    original = asset.read_bytes()
    asset.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Keeper"):
        restore_share.restore(root / "mixed", urdf)
    asset.write_bytes(original)
    for file in (settings, root / "incoming/low_run.json"):
        file.write_text(json.dumps(dict(json.loads(file.read_text()), imitation_mode=VIDEO_V1)))
    reject_mixed()


def test_standalone_50hz_run_has_no_migration_or_planner(tmp_path, source, monkeypatch):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("<robot/>")
    low = _trio(tmp_path / "training/milestones/update_0000003", 3, source)
    settings = low.parent.parent / "run.json"
    settings.write_text(json.dumps(dict(source, urdf_sha256=_digest(urdf))))
    out = tmp_path / "low.zip"
    share.pack(out, low=low)
    root = tmp_path / "receiver/shoumen"
    with ZipFile(out) as archive:
        archive.extractall(root.parent)
    assert not (root / share.PLANNER).exists()
    monkeypatch.setattr(restore_share, "ROOT", root)
    restore_share.restore(root / "new", urdf)
    restored = json.loads((root / "new/run.json").read_text())
    assert restored["resume_from"] is None
    assert "reward_migration" not in restored
    assert restored["physics_hz"] == 500 and restored["control_hz"] == 50
    assert restored["reward_profile"] == FIFTY_HZ
    assert restored["imitation_mode"] == KEEPER_V1
    for bad in (dict(control_hz=30), dict(physics_hz=1000), dict(reward_migration={})):
        settings.write_text(json.dumps(dict(source, urdf_sha256=_digest(urdf), **bad)))
        with pytest.raises(ValueError):
            share.pack(tmp_path / "bad.zip", low=low)
        assert not (tmp_path / "bad.zip").exists()
    with pytest.raises(ValueError, match="parent"):
        share.pack(tmp_path / "bad.zip", low=low, parent=low)
