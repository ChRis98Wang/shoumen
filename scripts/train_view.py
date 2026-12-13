"""Follow live GPU training environments in the native Isaac Sim viewport."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shoumen.train_view import main

if __name__ == "__main__":
    raise SystemExit(main())
