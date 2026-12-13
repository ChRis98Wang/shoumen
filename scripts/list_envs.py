"""List environments using the standard Isaac Lab CLI options."""

import sys

from isaaclab.cli.commands.list_envs import command_list_envs

if __name__ == "__main__":
    command_list_envs(sys.argv[1:])
