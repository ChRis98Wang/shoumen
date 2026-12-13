"""A pilot cannot pass as a reward-only comparison if control, budgets or lineage changed."""

import json
from copy import deepcopy

import pytest

from scripts.compare_eval import training_pair
from scripts.paired_rewards import (
    FINGERPRINT,
    REWARD,
    SKILLS,
    paired_budget,
    reward_hash,
)


def trial(root, tag, rejected=0, trimmed=0):
    settings = {"preparation_steps": 6, "steady_gain": tag}
    source = dict.fromkeys(FINGERPRINT, "a7" * 32)
    source[REWARD] = tag * 32
    fingerprint = reward_hash(source)
    parent = {
        "reward_profile": "grip_v1",
        "updates": 100,
        "manifest_sha256": "cd" * 32,
        "checkpoint_sha256": {k + ".pt": "bc" * 32 for k in SKILLS},
    }
    run = root / tag
    run.mkdir()
    snap = run / "milestones/update_0000101"
    config = {
        "reward": {"grip_v2": settings, "bezier": {}},
        "update": 101,
        "checkpoint_dir": str(snap),
        "weights": {},
        "checkpoint_metadata": {},
    }
    setup = {
        "agent_cfgs": {},
        "horizon": 24,
        "num_envs": 12,
        "randomize": True,
        "grip_v2_settings": {"grip": settings, "base": {}},
        "reward_migration": parent,
        "reward_profile_sha256": fingerprint,
    }
    for i, name in enumerate(SKILLS):
        info = {
            "updates": 101,
            "seed": 41 + i,
            "skill_id": i + 1,
            "obs_dim": 438,
            "imitation_mode": "video_v1",
            "imitation_reference_sha256": "b0" * 32,
            "imitation_controller_sha256": "b1" * 32,
            "imitation_reward_sha256": "b2" * 32,
            "reward_profile": "grip_v2",
            "reward_profile_sha256": fingerprint,
            "reward_migration": deepcopy(parent),
            "sha256": tag * 32,
            "checkpoint": str(snap / f"{name}.pt"),
            "sample_steps": 9600 + 96 - rejected - trimmed,
        }
        config["weights"][name + ".pt"] = info["sha256"]
        config["checkpoint_metadata"][name] = info
        setup["agent_cfgs"][name] = {"seed": info["seed"]}
        row = {
            **info,
            "skill": name,
            "environment_seed": 135,
            "randomize": True,
            "horizon": 24,
            "num_envs": 4,
            "total_num_envs": 12,
            "collected_transitions": 96,
            "rejected_transitions": rejected,
            "rollout_trimmed_transitions": trimmed,
            "samples_this_update": 96 - rejected - trimmed,
        }
        (run / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
    (run / "run.json").write_text(json.dumps(setup))
    return config, source


def test_sample_budget_after_invalid_and_minibatch_trimming(tmp_path):
    a, x = trial(tmp_path, "a1")
    b, y = trial(tmp_path, "a2", rejected=1, trimmed=3)
    assert training_pair(a, b, "reward")["jump"] == [9696, 9692]
    result = paired_budget(a, b, x, y)
    assert not result["equal_valid_samples"]
    assert result["experiment"]["sidestep"]["accepted"] == 92
    c, z = trial(tmp_path, "a3")
    assert paired_budget(a, c, x, z)["equal_valid_samples"]


def test_parent_and_control_are_pinned(tmp_path):
    a, x = trial(tmp_path, "b1")
    b, y = trial(tmp_path, "b2")
    with pytest.raises(ValueError, match="Only the grip_v2"):
        paired_budget(a, b, x, {**y, FINGERPRINT[-1]: "aa" * 32})
    b["reward"]["grip_v2"]["preparation_steps"] = 1
    with pytest.raises(ValueError, match="preparation time"):
        paired_budget(a, b, x, y)
    b["reward"]["grip_v2"]["preparation_steps"] = 6
    b["checkpoint_metadata"]["jump"]["reward_migration"]["manifest_sha256"] = "00" * 32
    with pytest.raises(ValueError, match="parent"):
        paired_budget(a, b, x, y)


def test_requires_complete_training_log_and_same_exploration_seed(tmp_path):
    a, x = trial(tmp_path, "c1")
    b, y = trial(tmp_path, "c2")
    path = tmp_path / "c2/jump.jsonl"
    row = json.loads(path.read_text())
    row["environment_seed"] += 1
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="environment_seeds"):
        paired_budget(a, b, x, y)
    row["updates"] += 1
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Missing or repeated"):
        paired_budget(a, b, x, y)
