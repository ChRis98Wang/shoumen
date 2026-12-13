"""Generate fixed soccer launches and replay them on an empty CPU Newton pitch."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1044)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64 or args.count < 1:
        parser.error("Use an unsigned 64-bit seed and a positive shot count")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT / "src"))
    try:
        import torch

        from shoumen.soccer.replay import make_empty_goal_fixture

        torch.set_num_threads(1)
        output = args.output.expanduser()
        fixture = make_empty_goal_fixture(args.seed, args.count)
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(fixture, stream, indent=2, allow_nan=False)
                stream.write("\n")
                stream.close()
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
    except (AssertionError, ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Empty-goal replay failed: {exc}\n")
    print(f"{fixture['on_target_count']}/{fixture['count']} scored in the empty goal. Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
