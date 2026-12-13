"""Summarize live skill samples and checkpoint age without importing the simulator."""

import argparse
import json
from pathlib import Path
from statistics import median


def recent_rows(path, count):
    if not path.is_file():
        return []
    with path.open("rb") as stream:
        end = stream.seek(0, 2)
        size = min(end, count * 4096)
        while size:
            stream.seek(end - size)
            lines = stream.read(size).splitlines(keepends=True)
            if size < end:
                lines = lines[1:]
            if lines and not lines[-1].endswith(b"\n"):
                lines.pop()
            if size == end or len(lines) >= count:
                return [json.loads(line) for line in lines[-count:]]
            size = min(end, size * 2)
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--window", type=int, default=64, help="Number of recent updates per skill")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    path = args.run / "progress.json"
    if not path.is_file():
        parser.exit(1, f"Waiting for the first committed group in {args.run}\n")
    saved = json.loads(path.read_text())
    target = saved.get("steps_per_skill")
    print(f"Checkpoints: {args.run.resolve()}  |  target per skill: {target or 'update-based'}")
    for skill, checkpoint in saved["skills"].items():
        rows = recent_rows(args.run / f"{skill}.jsonl", args.window)
        # During crash recovery the trainer rolls speculative JSONL back to the
        # committed generation. Also tolerate old runs without GPU timing fields.
        live = rows[-1] if rows and rows[-1]["updates"] >= checkpoint["updates"] else checkpoint
        line = (f"{skill:8} live={live['updates']}  saved={checkpoint['updates']}  "
                f"samples={live['sample_steps']:,}")
        if rows and all(r.get("stage_steps") and r.get("update_seconds") for r in rows):
            skill_frames = sum(r["stage_steps"]["skill"] for r in rows)
            frames = sum(sum(r["stage_steps"].values()) for r in rows)
            if frames:
                line += f"  skill={100 * skill_frames / frames:.1f}%"
            line += f"  shared_update={median(r['update_seconds'] for r in rows):.2f}s"
        print(line)
    if saved.get("final_milestone"):
        print(f"Final: {args.run / saved['final_milestone']}")


if __name__ == "__main__":
    main()
