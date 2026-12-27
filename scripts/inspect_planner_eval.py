"""Check shot timing in a saved depth handoff evaluation. No Kit, GPU or new rollouts."""

import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from .eval_planner import KEYS, NAMES, sha, summarize
else:
    from eval_planner import KEYS, NAMES, sha, summarize

from shoumen.ego_clock import PLANNER_HZ
from shoumen.timing import CONTROL_HZ, PHYSICS_HZ


def command_readiness(rows):
    """Separate missing observations, an unavailable command and the choice to wait."""
    visible = Counter()
    ready = Counter()
    uncommitted = Counter()
    for row in rows:
        first = row["first_visible_decision"]
        allowed = row["first_ready_decision"]
        if first is not None:
            visible[str(first)] += 1
        if allowed is not None:
            ready[str(allowed)] += 1
        if row["decision"] is None:
            if allowed is not None:
                uncommitted["ready_but_waited"] += 1
            elif first is not None:
                uncommitted["visible_never_ready"] += 1
            else:
                uncommitted["never_visible"] += 1
    return {
        "ever_visible": sum(visible.values()),
        "ever_ready": sum(ready.values()),
        "first_visible_decision": dict(visible),
        "first_ready_decision": dict(ready),
        "never_visible": uncommitted["never_visible"],
        "visible_never_ready": uncommitted["visible_never_ready"],
        "ready_but_waited": uncommitted["ready_but_waited"],
    }


def contact_timing(
    rows, *, preparation, physics_hz, control_hz, planner_hz, window_ms=50
):
    """Offsets are relative to the scheduled key window, even if it was never reached."""
    if (
        (physics_hz, control_hz, planner_hz) != (PHYSICS_HZ, CONTROL_HZ, PLANNER_HZ)
        or window_ms < 0
        or preparation < 0
    ):
        raise ValueError("Invalid clock or preparation interval")
    decisions = Counter()
    contacts = []
    for row in rows:
        decision = row["decision"]
        if decision is None:
            if row["skill"] != "stand":
                raise ValueError("A moving skill requires a decision time")
            continue
        skill = row["skill"]
        if skill == "stand" or decision < 0:
            raise ValueError("Invalid committed skill")
        decisions[str(decision)] += 1
        frame = (
            decision * (control_hz // planner_hz)
            + preparation
            + int(KEYS[NAMES.index(skill)])
        )
        key_tick = frame * physics_hz // control_hz
        rec = {
            "lane": row["lane"],
            "skill": skill,
            "key_tick": key_tick,
            "reached": row["key_reached"],
        }
        for kind, field in (
            ("robot", "first_touch_tick"),
            ("front", "first_front_tick"),
        ):
            tick = row[field]
            rec[kind] = (
                None if tick is None else (int(tick) - key_tick) * 1000 / physics_hz
            )
        contacts.append(rec)

    def counts(kind, group):
        deltas = [r[kind] for r in group if r[kind] is not None]
        return {
            "trials": len(group),
            "with_contact": len(deltas),
            "contacts_without_reached_key": sum(
                r[kind] is not None and not r["reached"] for r in group
            ),
            "early": sum(x < -window_ms for x in deltas),
            "within": sum(abs(x) <= window_ms for x in deltas),
            "late": sum(x > window_ms for x in deltas),
            "median_ms": float(np.median(deltas)) if deltas else None,
        }

    return {
        "scheduled_key_offset_ms": "first physical touch minus scheduled key. Positive means after the key.",
        "window_ms": window_ms,
        "shots": len(rows),
        "committed": len(contacts),
        "decision_histogram": dict(decisions),
        "stand_front_contacts": sum(
            r["decision"] is None and r["first_front_tick"] is not None for r in rows
        ),
        "robot": counts("robot", contacts),
        "front": counts("front", contacts),
        "front_by_skill": {
            name: counts("front", [r for r in contacts if r["skill"] == name])
            for name in NAMES[1:]
        },
        "front_key_reached": counts("front", [r for r in contacts if r["reached"]]),
        "committed_offsets": contacts,
    }


def inspect(directory, window_ms=50):
    report = json.loads((directory / "report.json").read_text())
    mode = report["identity"]["vision_mode"]
    if mode not in ("depth", "ego-depth", "relative-depth") or report["protocol"] != f"{mode}-handoff-v1":
        raise ValueError("Use the frozen output of scripts/eval_planner.py")
    for name in ("shots.csv", "controls.npz", "planner.pt"):
        expected = (
            report["policy_sha256"]
            if name == "planner.pt"
            else report["checksums"][name]
        )
        if sha(directory / name) != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    identity = report["identity"]
    if (identity["planner_hz"], identity["control_hz"], report["runtime"]["physics_hz"]) != (
        PLANNER_HZ, CONTROL_HZ, PHYSICS_HZ
    ):
        raise ValueError("Incompatible timing. Re-evaluate with the 50 Hz controller.")
    prep = identity.get("catch", {}).get("preparation_steps", 0)
    with np.load(directory / "controls.npz", allow_pickle=False) as data:
        rows, stats = summarize(dict(data), prep)
    if any(stats[key] != report[key] for key in stats):
        raise ValueError("First-shot events differ from the recorded report")
    times = contact_timing(
        rows,
        preparation=prep,
        physics_hz=report["runtime"]["physics_hz"],
        control_hz=identity["control_hz"],
        planner_hz=identity["planner_hz"],
        window_ms=window_ms,
    )
    return {
        **times,
        "readiness": command_readiness(rows),
        "planner_update": report["planner_update"],
        "policy_sha256": report["policy_sha256"],
        "seed": report["seed"],
        "deterministic": report["deterministic"],
        "overall": stats["overall"],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--window-ms",
        type=int,
        default=50,
        help="Half-width of the diagnostic band in milliseconds",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New JSON file including first-touch timing in each committed lane",
    )
    args = parser.parse_args()
    result = inspect(args.directory, args.window_ms)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    gate = result["readiness"]
    print(
        f"shots {result['shots']} | visible {gate['ever_visible']} | ready {gate['ever_ready']} | "
        f"committed {result['committed']} | ready but waited {gate['ready_but_waited']}"
    )
    if not result["committed"]:
        print("No skill was scheduled. First-touch offsets are undefined.")
        return
    for key in ("robot", "front", "front_key_reached"):
        data = result[key]
        print(
            f"{key} | touched {data['with_contact']}/{data['trials']} | "
            f"early {data['early']} | ±{args.window_ms} ms {data['within']} | late {data['late']} | "
            f"median offset (ms) {data['median_ms']}"
        )
    print(
        "Offsets refer to a planned key window. Contact alone cannot establish a save or a hold."
    )


if __name__ == "__main__":
    main()
