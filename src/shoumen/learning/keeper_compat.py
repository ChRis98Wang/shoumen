"""Compatibility at the 50 Hz Keeper runtime boundary only."""

from shoumen.learning.imitation import KEEPER_V1, verify_imitation_identity
from shoumen.learning.reward_profiles import FIFTY_HZ


# The controller hash covers the entire Tracker DR implementation. The added
# deploy-wide preset preserves the existing controller and old preset paths.
# Pin both revisions so any further source change needs its own review.
_F7AB86C_CONTROLLER = "a734e7aa0a2469ec385f2ae0d5009ad86cc65c75d56301e139c0bf6c0c0c7cb2"
_WIDE_CONTROLLER = "5c1c206d7ecdb0a847d7e1b11f3efd70cfc0ebedd2044b0b78f9067b353e2dad"


def verify_runtime_imitation_identity(saved, expected, location):
    """Return the original identity so cross-file checks stay exact.

    Callers also verify the reward profile and clock against the current code.
    Never use this for comparing two artifacts in the same generation.
    """
    if (saved.get("trainer") == "rsl_rl" and saved.get("reward_profile") == FIFTY_HZ
            and expected.get("imitation_mode") == KEEPER_V1
            and expected.get("imitation_controller_sha256") == _WIDE_CONTROLLER
            and saved.get("imitation_controller_sha256") == _F7AB86C_CONTROLLER):
        expected = dict(expected, imitation_controller_sha256=_F7AB86C_CONTROLLER)
    verify_imitation_identity(saved, expected, location)
    return expected
