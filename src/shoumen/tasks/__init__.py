"""Discover registered goalkeeper tasks using the Isaac Lab external-project convention."""

from isaaclab_tasks.utils import import_packages

import_packages(__name__, ["utils", ".mdp"])
