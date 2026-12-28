"""CPU checks of historical Keeper weights, native PPO state and curve provenance."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest
import torch

from scripts.evaluate_milestone import validate_milestone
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


def test_legacy_to_goal180_native_resume(tmp_path, monkeypatch):
    # Exercise actual RSL-RL save/load on CPU with generated weights. No
    # field data or private reference poses are necessary to test migration.
    monkeypatch.setattr("shoumen.learning.keeper_motion.keeper_reference",
                        lambda: SimpleNamespace(fingerprint="a" * 64))
    fork_rng = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda devices: fork_rng(devices=[]))
    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", "legacy")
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
    lanes = []
    for skill in SKILL_IDS:
        lane = runner._Lane.create(skill, configs[SKILL_NAMES[skill]], device, slices[skill], obs, {}, base, None)
        # Populate a full Adam state for one synthetic generation.
        opt = lane.algorithm.optimizer
        for group in opt.param_groups:
            for p in group["params"]:
                p.grad = torch.zeros_like(p)
        opt.step()
        lane.updates = lane.rsl_updates = 35000
        lane.sample_steps = lane.rsl_sample_steps = 35000 * 80
        lane.last_metric = {"previous": True}
        lane.checkpoint(base, urdf, reward_file_digest(urdf), True, {"backend": "newton"}, identity)
        lanes.append(lane)
    _publish_round(base, lanes, dict(identity, milestone_base=0, milestone_every=250), 35000)
    frozen = base / "milestones/update_0035000"
    hashes = {lane.name: reward_file_digest(frozen / (lane.name + ".pt")) for lane in lanes}

    def run(out, parent=None, skills=SKILL_IDS):
        out.mkdir(exist_ok=True)
        return runner._train_locked(
            skills, out, None, resume_from=parent, total_updates=35000, steps_per_skill=None, num_envs=6,
            horizon=40, device=device, seed=None, skill_seeds=None, nominal=None, urdf=urdf,
            milestone_base=None, milestone_every=None, env_factory=lambda *a, **kw: nullcontext(env),
            view_skill=None, physics="newton", imitation_mode=None, agent_cfg=None,
        )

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
