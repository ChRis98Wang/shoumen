"""CPU checks of historical Keeper weights, native PPO state and curve provenance."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest
import torch

from scripts.evaluate_milestone import milestone_hashes, validate_milestone
from scripts.goal180_payload import training_command
from shoumen import rsl_runner as runner
from shoumen.evaluate_skills import SKILL_IDS
from shoumen.learning import goal_curve, reward_profiles
from shoumen.learning.imitation import KEEPER_V1, imitation_identity
from shoumen.learning.motion import SKILL_NAMES
from shoumen.learning.reward_profiles import (
    FIFTY_HZ, legacy_curve_reward, reward_file_digest, reward_identity, saved_reward_identity,
)
from shoumen.learning.soft_landing import landing_identity
from shoumen.play_skills import load_skill_actors
from shoumen.sim.tracker_dr import request
from shoumen.train_gpu import _publish_round


def test_reviewed_curve_fingerprints_and_source_mutations(monkeypatch):
    old = legacy_curve_reward()
    assert old["reward_profile_sha256"] == "3b06a384ab8891252644f5ebdbd140483d8369c5ceb30a661357a6518bf77272"
    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", "goal180")
    new = reward_identity(FIFTY_HZ)
    assert new["curve_profile"] == "goal180" and "curve_parent_sha256" not in new
    assert new["reward_profile_sha256"] != old["reward_profile_sha256"]
    with pytest.raises(ValueError, match="curve parents"):
        saved_reward_identity(dict(new, curve_parent_sha256={"jump": "a" * 64}))
    with pytest.raises(ValueError, match="curve profile"):
        saved_reward_identity(dict(old, curve_profile="unknown"))
    monkeypatch.setattr("shoumen.soccer.shooting.GOAL_HEIGHT", 1.3)
    assert reward_identity(FIFTY_HZ) != new and legacy_curve_reward() == old
    monkeypatch.setattr(reward_profiles, "reward_file_digest",
                        lambda path: "f" * 64 if path.name == "front_pair.py" else reward_file_digest(path))
    with pytest.raises(ValueError, match="reviewed legacy"):
        legacy_curve_reward()


def _frozen_trio(tmp_path, monkeypatch, *, profile, update):
    # Exercise actual RSL-RL save/load on CPU with generated weights. No
    # field data or private reference poses are necessary to test migration.
    monkeypatch.setattr("shoumen.learning.keeper_motion.keeper_reference",
                        lambda: SimpleNamespace(fingerprint="a" * 64))
    fork_rng = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda devices: fork_rng(devices=[]))
    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", profile)
    base = tmp_path / "base"
    base.mkdir()
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("<robot />")
    device = torch.device("cpu")
    obs = torch.zeros(6, 438)
    slices = {skill: slice(2*i, 2*i+2) for i, skill in enumerate(SKILL_IDS)}
    env = SimpleNamespace(reset=lambda: obs, skill_slices=slices)
    configs = runner._lane_configs(SKILL_IDS, [None]*3, None, device, 40, None, None, 250,
                                   runner.NEWTON_BATCH_TASK_ID, reward_profile=FIFTY_HZ)
    identity = dict(imitation_identity(KEEPER_V1), **reward_identity(FIFTY_HZ),
                    tracker_dr=request("deploy-wide"), soft_landing=landing_identity())
    # Use the actual controller fingerprint from 8854868 with synthetic weights.
    identity["imitation_controller_sha256"] = "b870bdcf974ac9753fda91ea562332527b018b9aaf80e0e09f8cfb7983051e8c"
    if profile == "goal180":
        identity["curve_parent_sha256"] = {k: "a" * 64 for k in ("sidestep", "dive", "jump")}
    lanes = []
    for skill in SKILL_IDS:
        lane = runner._Lane.create(skill, configs[SKILL_NAMES[skill]], device, slices[skill], obs, {}, base, None)
        # Populate a full Adam state for one synthetic generation.
        opt = lane.algorithm.optimizer
        for group in opt.param_groups:
            for p in group["params"]:
                p.grad = torch.zeros_like(p)
        opt.step()
        lane.updates = lane.rsl_updates = update
        lane.sample_steps = lane.rsl_sample_steps = update * 80
        lane.last_metric = {"previous": True}
        lane.checkpoint(base, urdf, reward_file_digest(urdf), True, {"backend": "newton"}, identity)
        lanes.append(lane)
    _publish_round(base, lanes, dict(identity, milestone_base=0, milestone_every=250), update)
    frozen = base / f"milestones/update_{update:07d}"
    hashes = {lane.name: reward_file_digest(frozen / (lane.name + ".pt")) for lane in lanes}

    def run(out, parent=None, skills=SKILL_IDS, preset=None):
        out.mkdir(exist_ok=True)
        return runner._train_locked(
            skills, out, None, resume_from=parent, total_updates=update, steps_per_skill=None, num_envs=6,
            horizon=40, device=device, seed=None, skill_seeds=None, nominal=None, urdf=urdf,
            milestone_base=None, milestone_every=None, env_factory=lambda *a, **kw: nullcontext(env),
            view_skill=None, physics="newton", imitation_mode=None, agent_cfg=None, tracker_dr=request(preset),
        )

    return run, frozen, hashes, identity, urdf


def test_legacy_to_goal180_native_resume(tmp_path, monkeypatch):
    run, frozen, hashes, identity, urdf = _frozen_trio(tmp_path, monkeypatch, profile="legacy", update=35000)
    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", "goal180")
    assert all("curve_profile" not in v for v in load_skill_actors(frozen)[2].values())
    validate_milestone(frozen, dict(urdf_sha256=reward_file_digest(urdf)))
    out = tmp_path / "wide"
    with pytest.raises(ValueError, match="synchronized three-skill"):
        run(out, frozen, SKILL_IDS[:1])
    with pytest.raises(ValueError, match="separate --output"):
        run(frozen / "wrong", frozen)
    result = run(out, frozen)
    assert run(out) == result
    new = out / "milestones/update_0035000"
    validate_milestone(new, dict(urdf_sha256=reward_file_digest(urdf)))
    assert len(load_skill_actors(new)[1]) == 3
    for path in (out / "run.json", new / "manifest.json"):
        saved = json.loads(path.read_text())
        assert saved["curve_parent_sha256"] == hashes and saved["curve_profile"] == "goal180"
        assert saved["soft_landing"] == identity["soft_landing"] and saved["tracker_dr"] == identity["tracker_dr"]
    for name in hashes:
        before = torch.load(frozen / f"{name}.pt", weights_only=True)
        after = torch.load(new / f"{name}.pt", weights_only=True)
        for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
            torch.testing.assert_close(after[key], before[key], atol=0, rtol=0)
        info = after["infos"]
        assert info["curve_parent_sha256"] == hashes and info["curve_profile"] == "goal180"
        assert info["origin"]["kind"] == "curve_transfer" and info["last_metric"] is None
    assert run(tmp_path / "same", new)["curve_parent_sha256"] == hashes
    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", "legacy")
    with pytest.raises(ValueError, match="curve profile"):
        run(tmp_path / "reverse", new)
    with pytest.raises(ValueError, match="curve profile"):
        load_skill_actors(new)
    with pytest.raises(ValueError, match="curve profile"):
        validate_milestone(new, dict(urdf_sha256=reward_file_digest(urdf)))


def test_goal180_payload_resume_from_reviewed_40000(tmp_path, monkeypatch):
    run, frozen, hashes, identity, urdf = _frozen_trio(tmp_path, monkeypatch, profile="goal180", update=40000)
    out = tmp_path / "payload"
    report = tmp_path / "report.json"
    config = dict(checkpoint_dir=str(frozen), evaluation_curve_profile="goal180", update=40000,
                  weights=milestone_hashes(frozen), urdf=str(urdf))
    report.write_text(json.dumps(dict(config=config)))
    (frozen.parents[1] / "run.json").write_text(json.dumps(dict(num_envs=6, horizon=40, milestone_every=250)))
    command = training_command(report, output=out)
    assert command[command.index("--total-updates") + 1] == "40002"
    assert command[command.index("--num-envs") + 1] == "6"
    assert command[command.index("--resume-from") + 1] == str(frozen)
    preset = command[command.index("--dr-preset") + 1]
    assert preset == "deploy-wide-3kg"
    validate_milestone(frozen, dict(urdf_sha256=reward_file_digest(urdf)))
    assert len(load_skill_actors(frozen)[1]) == 3
    result = run(out, frozen, preset=preset)
    assert run(out, frozen, preset=preset) == result
    assert training_command(tmp_path, 50000, out) == command[:-1] + ["50000"]
    assert result["curve_parent_sha256"] == identity["curve_parent_sha256"]
    assert result["tracker_dr"] == request(preset) and result["soft_landing"] == identity["soft_landing"]
    current = imitation_identity(KEEPER_V1)["imitation_controller_sha256"]
    assert current != identity["imitation_controller_sha256"]
    assert result["imitation_controller_sha256"] == current
    new = out / "milestones/update_0040000"
    validate_milestone(new, dict(urdf_sha256=reward_file_digest(urdf)))
    for name in hashes:
        before = torch.load(frozen / f"{name}.pt", weights_only=True)
        after = torch.load(new / f"{name}.pt", weights_only=True)
        for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
            torch.testing.assert_close(after[key], before[key], atol=0, rtol=0)
        info = after["infos"]
        assert info["updates"] == 40000 and info["last_metric"] is None
        assert info["origin"]["kind"] == "tracker_resume"
        assert info["origin"]["tracker_dr"] == request("deploy-wide")
        assert info["tracker_dr"] == request("deploy-wide-3kg")
    assert milestone_hashes(frozen) == config["weights"]
    with pytest.raises(ValueError, match="Tracker DR changed"):
        run(out, frozen, preset="deploy-wide")
    config["weights"]["jump.pt"] = "0" * 64
    report.write_text(json.dumps(dict(config=config)))
    with pytest.raises(ValueError, match="changed after evaluation"):
        training_command(report, output=out)
