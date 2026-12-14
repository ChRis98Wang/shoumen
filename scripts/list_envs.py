"""List environments using the standard Isaac Lab CLI options."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import shoumen.tasks  # noqa: F401  # Register this checkout before discovery.

from isaaclab.cli.commands.list_envs import command_list_envs

if __name__ == "__main__":
    command_list_envs(sys.argv[1:])
