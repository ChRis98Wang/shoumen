"""Only explicit three-skill PPO transfers cross the recovery-controller boundary."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from shoumen import rsl_runner
from shoumen.evaluate_skills import SKILL_IDS, _frozen_identity, load_policy
from shoumen.learning.imitation import (
    KEEPER_V1, imitation_identity, saved_imitation_identity, verify_imitation_identity,
)
from shoumen.learning.keeper_compat import verify_deploy_parent, verify_runtime_imitation_identity
from shoumen.learning.motion import SKILL_NAMES
from shoumen.learning.reward_profiles import FIFTY_HZ, reward_file_digest, reward_identity
from shoumen.play_skills import load_skill_actors
from shoumen.sim.tracker_dr import request
from shoumen.train_gpu import _publish_round


WIDE = "5c1c206d7ecdb0a847d7e1b11f3efd70cfc0ebedd2044b0b78f9067b353e2dad"


@pytest.fixture
def original(monkeypatch):
    # Use the original metadata, without depending on local motion files.
    reference = SimpleNamespace(fingerprint="4cc77a4302bef8395ea33540d5400c0290047a2c9c60961be8067009bed05cf3")
    monkeypatch.setattr("shoumen.learning.keeper_motion.keeper_reference", lambda: reference)
    return {
        **imitation_identity(KEEPER_V1), **reward_identity(FIFTY_HZ), "trainer": "rsl_rl",
        "imitation_reward_sha256": "34f1a493b2d15dc931fe2d88aee2ec4f8bdfd1cdf67309a4667709beaff337a3",
        "reward_profile_sha256": "b1f6c4b31854ba006b2991e9855afd4f72f47d153515f0d5ef2692f43ac14ad2",
        "imitation_controller_sha256": "a734e7aa0a2469ec385f2ae0d5009ad86cc65c75d56301e139c0bf6c0c0c7cb2",
    }


def test_compatibility_is_one_way_and_only_at_runtime(original):
    current = imitation_identity(KEEPER_V1)
    saved = saved_imitation_identity(original)
    assert saved != current
    # The previous DR-only revision could interpret the earlier controller.
    assert verify_runtime_imitation_identity(original, dict(current, imitation_controller_sha256=WIDE), "old") == saved
    with pytest.raises(ValueError, match="fingerprints differ"):
        _frozen_identity(original, "old")
    with pytest.raises(ValueError, match="fingerprints differ"):
        verify_imitation_identity(original, current, "mixed generation")
    with pytest.raises(ValueError, match="fingerprints differ"):
        verify_runtime_imitation_identity(original | current, saved, "reverse")
    with pytest.raises(ValueError, match="fingerprints differ"):
        verify_runtime_imitation_identity(original, dict(current, imitation_controller_sha256="d" * 64), "future")


@pytest.mark.parametrize("key,wrong", [
    ("trainer", "external"), ("imitation_reference_sha256", "a" * 64),
    ("imitation_controller_sha256", "b" * 64), ("imitation_reward_sha256", "c" * 64),
    ("imitation_action_scale_rad", [1.] * 12), ("reward_profile_sha256", "e" * 64),
    ("physics_hz", 1000), ("control_hz", 30),
])
def test_compatibility_retains_identity_checks(original, key, wrong):
    with pytest.raises(ValueError):
        verify_deploy_parent(original | {key: wrong}, imitation_identity(KEEPER_V1), reward_identity(FIFTY_HZ), "bad")


@pytest.mark.parametrize("preset", ["deploy", "deploy-wide"])
def test_explicit_keeper_transfer_and_restart(original, tmp_path, monkeypatch, preset):
    if preset == "deploy-wide":
        original = dict(original, imitation_controller_sha256=WIDE)
    # Real 438-input RSL-RL actors, critics and Adam state, without a GPU or physics.
    fork_rng = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda devices: fork_rng(devices=[]))
    root = tmp_path / "parent"
    root.mkdir()
    output = tmp_path / "recovery"
    output.mkdir()
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("<robot />")
    device = torch.device("cpu")
    obs = torch.zeros(6, 438)
    slices = {skill: slice(2*i, 2*i+2) for i, skill in enumerate(SKILL_IDS)}
    env = SimpleNamespace(reset=lambda: obs, skill_slices=slices)
    factory = Mock(side_effect=RuntimeError("stop before simulation"))

    def start(directory, source=None, selected=SKILL_IDS, *, soft_landing=None):
        return rsl_runner._train_locked(
            selected, directory, None, resume_from=source, total_updates=22750, steps_per_skill=None,
            num_envs=6, horizon=40, device=device, seed=None, skill_seeds=None, nominal=None, urdf=urdf,
            milestone_base=None, milestone_every=None, env_factory=factory, view_skill=None, physics="newton",
            imitation_mode=None, agent_cfg=None, tracker_dr=request("deploy-wide"),
            soft_landing=soft_landing,
        )

    configs = rsl_runner._lane_configs(SKILL_IDS, [None]*3, None, device, 40, None, None, 250,
                                       rsl_runner.NEWTON_BATCH_TASK_ID, reward_profile=FIFTY_HZ)
    lanes = []
    identity = dict(original, tracker_dr=request(preset))
    for skill in SKILL_IDS:
        lane = rsl_runner._Lane.create(skill, configs[SKILL_NAMES[skill]], device, slices[skill], obs, {}, root, None)
        # Populate actual per-parameter moments on a synthetic rollout. Only
        # the saved counters and parent identity stand in for the field run.
        alg = lane.algorithm
        sample = rsl_runner._policy_observations(obs[slices[skill]])
        with torch.no_grad():
            for _ in range(40):
                actions = alg.act(sample)
                alg.process_env_step(sample, -actions.square().mean(1), torch.zeros(2, dtype=torch.bool), {})
            alg.compute_returns(sample)
        alg.update()
        lane.updates = lane.rsl_updates = 22750
        lane.sample_steps = lane.rsl_sample_steps = 500000
        lane.last_metric = {"previous": True}
        lane.checkpoint(root, urdf, reward_file_digest(urdf), True, {"backend": "newton"}, identity)
        lanes.append(lane)
    run = dict(identity, milestone_base=0, milestone_every=250)
    (root / "run.json").write_text(json.dumps(run))
    _publish_round(root, lanes, run, 23000)
    frozen = root / "milestones/update_0022750"
    with pytest.raises(ValueError, match="fingerprints differ"):
        load_skill_actors(frozen)
    with pytest.raises(ValueError, match="fingerprints differ"):
        start(root)
    with pytest.raises(ValueError, match="synchronized three-skill"):
        start(output, frozen, SKILL_IDS[:1])
    factory.assert_not_called()
    with pytest.raises(RuntimeError, match="stop before simulation"):
        start(output, frozen)
    resumed = json.loads((output / "run.json").read_text())
    assert resumed["tracker_dr"] == request("deploy-wide")
    assert saved_imitation_identity(resumed) == imitation_identity(KEEPER_V1)
    assert resumed["reward_profile_sha256"] == reward_identity(FIFTY_HZ)["reward_profile_sha256"]
    assert resumed["keeper_transfer"]["reward_profile_sha256"] == original["reward_profile_sha256"]
    assert resumed["keeper_transfer"]["updates"] == 22750
    assert resumed["keeper_transfer"]["source"] == str(frozen)

    # Retry after writing run.json but before the first local generation.
    jump = frozen / "jump.pt"
    raw = jump.read_bytes()
    state = torch.load(jump, weights_only=True)
    state["optimizer_state_dict"]["state"].popitem()
    torch.save(state, jump)
    with pytest.raises(ValueError, match="complete 50 Hz Keeper PPO"):
        start(output)
    jump.write_bytes(raw)
    manifest = frozen / "manifest.json"
    old = manifest.read_text()
    manifest.write_text(old + "\n")
    with pytest.raises(ValueError, match="keeper_transfer"):
        start(output)
    manifest.write_text(json.dumps(json.loads(old) | {"tracker_dr": request("baseline")}))
    with pytest.raises(ValueError, match="disagree on Tracker DR"):
        start(output)
    manifest.write_text(old)

    factory.side_effect = None
    factory.return_value = nullcontext(env)
    result = start(output)
    assert result["updates"] == 22750
    assert factory.call_args.kwargs["tracker_dr"] == request("deploy-wide")
    for lane in lanes:
        name = lane.name + ".pt"
        before = torch.load(frozen / name, weights_only=True)
        after = torch.load(output / name, weights_only=True)
        assert after["iter"] == before["iter"] == 22749
        for k in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
            torch.testing.assert_close(after[k], before[k], atol=0, rtol=0)
        info = after["infos"]
        for k in ("torch_rng_state", "cuda_rng_state", "sample_steps", "updates", "completed_episodes"):
            torch.testing.assert_close(info[k], before["infos"][k])
        assert info["last_metric"] is None and info["origin"]["kind"] == "keeper_transfer"
        assert info["origin"]["imitation_controller_sha256"] == original["imitation_controller_sha256"]
        assert info["origin"]["tracker_dr"] == identity["tracker_dr"]
        assert resumed["keeper_transfer"]["checkpoint_sha256"][name] == reward_file_digest(frozen / name)
        assert not (output / (lane.name + ".jsonl")).exists()

    # Once local checkpoints exist the parent is not required on restart.
    frozen.rename(frozen.with_name("archived"))
    assert start(output) == result
    snapshot = output / "milestones/update_0022750"
    assert len(load_skill_actors(snapshot)[1]) == 3
    # This is now a current-generation Keeper snapshot. Import its actual PPO
    # state under a separate, opt-in training objective, then restart locally.
    soft = tmp_path / "soft"
    soft.mkdir()
    run = start(soft, snapshot, soft_landing=True)
    assert start(soft) == run
    soft_snapshot = soft / "milestones/update_0022750"
    assert json.loads((soft_snapshot / "manifest.json").read_text())["soft_landing"] == run["soft_landing"]
    assert len(load_skill_actors(soft_snapshot)[1]) == 3
    for lane in lanes:
        name = lane.name + ".pt"
        parent = torch.load(snapshot / name, weights_only=True)
        child = torch.load(soft_snapshot / name, weights_only=True)
        assert child["infos"]["soft_landing"] == run["soft_landing"]
        assert child["infos"]["origin"]["kind"] == "soft_landing"
        assert child["infos"]["last_metric"] is None
        for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
            torch.testing.assert_close(child[key], parent[key], atol=0, rtol=0)
    payload = torch.load(snapshot / "sidestep.pt", weights_only=True)
    for key, value, error in [("control_hz", 30, "500 Hz"), ("reward_profile_sha256", "d" * 64, "Reward profile")]:
        invalid = dict(payload, infos=payload["infos"] | {key: value})
        torch.save(invalid, tmp_path / "bad.pt")
        with pytest.raises(ValueError, match=error):
            load_policy(tmp_path / "bad.pt", SKILL_IDS[0])


def test_python_entry_defaults_only_fresh_randomized_keeper_to_wide(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(torch, "set_float32_matmul_precision", Mock())
    start = Mock()
    monkeypatch.setattr(rsl_runner, "_train_locked", start)
    rsl_runner.train_rsl_gpu()
    output = start.call_args.args[1]
    assert output == tmp_path / "runs/50-recovery-realign"
    assert start.call_args.kwargs["tracker_dr"] == request("deploy-wide")
    for options in ({"nominal": True}, {"resume_from": tmp_path / "frozen"}):
        rsl_runner.train_rsl_gpu(**options)
        assert start.call_args.kwargs["tracker_dr"] is None
    (output / "run.json").touch()
    rsl_runner.train_rsl_gpu()
    assert start.call_args.kwargs["tracker_dr"] is None
