"""Launch the registered Isaac Lab training task from this checkout."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shoumen.train_native import main


if __name__ == "__main__":
    main()
