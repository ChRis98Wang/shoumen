"""Check the training lineage and actual sample count for a recovery reward trial."""

import json
from hashlib import sha256
from pathlib import Path

REWARD = "src/shoumen/learning/grip_v2.py"
FINGERPRINT = (
    "src/shoumen/learning/bezier_reward.py",
    "src/shoumen/learning/front_pair.py",
    "src/shoumen/sim/grip_task.py",
    REWARD,
    "src/shoumen/sim/grip_v2.py",
)
SKILLS = ("sidestep", "dive", "jump")


def reward_hash(source):
    return sha256(
        b"".join(bytes.fromhex(source[path]) for path in FINGERPRINT)
    ).hexdigest()


def check_trial_sources(a, b, source_a, source_b):
    """Allow the isolated reward implementation to differ, never the control path."""
    changes = {
        k
        for k in source_a.keys() | source_b.keys()
        if source_a.get(k) != source_b.get(k)
    }
    if changes != {REWARD} or REWARD not in source_a or REWARD not in source_b:
        raise ValueError("Only the grip_v2 reward source may change in this comparison")
    base = a["reward"]
    trial = b["reward"]
    if {k: v for k, v in base.items() if k != "grip_v2"} != {
        k: v for k, v in trial.items() if k != "grip_v2"
    }:
        raise ValueError("Base or pair reward changed")
    if base["grip_v2"]["preparation_steps"] != trial["grip_v2"]["preparation_steps"]:
        raise ValueError("Changing preparation time alters the control experiment")
    if a["update"] != b["update"]:
        raise ValueError("Use the same update in each reward trial")
    parent = a["checkpoint_metadata"]["sidestep"]["reward_migration"]
    if (
        parent.get("reward_profile") != "grip_v1"
        or parent["updates"] >= a["update"]
        or not parent.get("manifest_sha256")
        or set(parent.get("checkpoint_sha256", {})) != {f"{s}.pt" for s in SKILLS}
    ):
        raise ValueError("A common trained parent trio is required")
    for config, source in ((a, source_a), (b, source_b)):
        for name in SKILLS:
            meta = config["checkpoint_metadata"][name]
            if (
                meta.get("reward_profile") != "grip_v2"
                or meta.get("reward_migration") != parent
                or meta.get("reward_profile_sha256") != reward_hash(source)
            ):
                raise ValueError(
                    "Reward fingerprint or parent does not match the frozen policy"
                )
    return parent


def training_log(config, parent):
    """Verify only the prefix ending at the evaluated milestone. The trainer can remain active."""
    snapshot = Path(config["checkpoint_dir"])
    run = snapshot.parents[1]
    setup = json.loads((run / "run.json").read_text())
    if (
        setup["reward_migration"] != parent
        or setup["grip_v2_settings"]["grip"] != config["reward"]["grip_v2"]
        or setup["grip_v2_settings"]["base"] != config["reward"]["bezier"]
    ):
        raise ValueError("Training and evaluation disagree about recovery settings")
    end = config["update"]
    count = end - parent["updates"]
    data = {}
    for name in SKILLS:
        meta = config["checkpoint_metadata"][name]
        if (
            Path(meta["checkpoint"]) != snapshot / f"{name}.pt"
            or setup["reward_profile_sha256"] != meta["reward_profile_sha256"]
            or setup["agent_cfgs"][name]["seed"] != meta["seed"]
        ):
            raise ValueError(f"{name} does not belong to the requested run")
        rows = []
        with (run / f"{name}.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["updates"] != parent["updates"] + len(rows) + 1:
                    raise ValueError("Missing or repeated update in the training log")
                if (
                    row["skill"] != name
                    or row["seed"] != meta["seed"]
                    or row["reward_profile_sha256"] != meta["reward_profile_sha256"]
                    or row["reward_migration"] != parent
                    or row["horizon"] != setup["horizon"]
                    or row["total_num_envs"] != setup["num_envs"]
                    or row["randomize"] != setup["randomize"]
                    or row["collected_transitions"] != row["num_envs"] * row["horizon"]
                ):
                    raise ValueError("Inconsistent sampling or policy metadata")
                counts = (
                    row["samples_this_update"],
                    row["rejected_transitions"],
                    row["rollout_trimmed_transitions"],
                )
                if min(counts) < 0 or sum(counts) != row["collected_transitions"]:
                    raise ValueError(
                        "Valid, rejected and trimmed samples must add up to the full rollout"
                    )
                rows.append(row)
                if row["updates"] == end:
                    break
        if len(rows) != count or rows[-1]["sample_steps"] != meta["sample_steps"]:
            raise ValueError("The logged samples do not match the checkpoint")
        start = meta["sample_steps"] - sum(r["samples_this_update"] for r in rows)
        expected = start
        for r in rows:
            expected += r["samples_this_update"]
            if r["sample_steps"] != expected:
                raise ValueError(
                    "Training sample counter changed inside a rollout sequence"
                )
        data[name] = {
            "initial_steps": start,
            "collected": sum(r["collected_transitions"] for r in rows),
            "rejected": sum(r["rejected_transitions"] for r in rows),
            "trimmed": sum(r["rollout_trimmed_transitions"] for r in rows),
            "accepted": expected - start,
            "environment_seeds": sorted({r["environment_seed"] for r in rows}),
        }
    ignore = {
        "steps_per_skill",
        "total_updates",
        "grip_v2_settings",
        "reward_profile_sha256",
    }
    return {k: v for k, v in setup.items() if k not in ignore}, data


def paired_budget(a, b, source_a, source_b):
    parent = check_trial_sources(a, b, source_a, source_b)
    setup_a, data_a = training_log(a, parent)
    setup_b, data_b = training_log(b, parent)
    if setup_a != setup_b:
        raise ValueError(
            "Training settings changed outside the reward or final stopping point"
        )
    for skill in SKILLS:
        for field in ("initial_steps", "collected", "environment_seeds"):
            if data_a[skill][field] != data_b[skill][field]:
                raise ValueError(f"{skill} has different {field} across reward runs")
        if len(data_a[skill]["environment_seeds"]) != 1:
            raise ValueError(
                "Use uninterrupted training segments with the same initial environment seed"
            )
    return {
        "parent_update": parent["updates"],
        "updates": a["update"] - parent["updates"],
        "equal_valid_samples": all(
            data_a[k]["accepted"] == data_b[k]["accepted"] for k in SKILLS
        ),
        "baseline": data_a,
        "experiment": data_b,
        "source_sha256": [source_a[REWARD], source_b[REWARD]],
    }
