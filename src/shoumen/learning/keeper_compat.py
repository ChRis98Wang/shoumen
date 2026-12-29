"""Keep frozen Keeper inference separate from explicit native PPO transfers."""

from shoumen.learning.imitation import KEEPER_V1, verify_imitation_identity
from shoumen.learning.reward_profiles import FIFTY_HZ, verify_reward_identity


# The controller hash covers the entire Tracker DR implementation. The added
# deploy-wide preset preserves the existing controller and old preset paths.
# Pin both revisions so any further source change needs its own review.
_F7AB86C_CONTROLLER = "a734e7aa0a2469ec385f2ae0d5009ad86cc65c75d56301e139c0bf6c0c0c7cb2"
_WIDE_CONTROLLER = "5c1c206d7ecdb0a847d7e1b11f3efd70cfc0ebedd2044b0b78f9067b353e2dad"

# 8854868 -> payload presets. Existing sampler paths and controller math are
# unchanged. Keep cross-file checks exact and accept only this reviewed pair.
_PRE_PAYLOAD_CONTROLLER = "b870bdcf974ac9753fda91ea562332527b018b9aaf80e0e09f8cfb7983051e8c"
_PAYLOAD_CONTROLLER = "b664b97a888f68b30c24bb297202ac867dc033fff5b47e1a477b3158b7bf9bf8"

_DEPLOY_REWARD = "b1f6c4b31854ba006b2991e9855afd4f72f47d153515f0d5ef2692f43ac14ad2"


def is_deploy_parent(saved):
    """Only these two reviewed pre-realignment controller/reward pairs may migrate."""
    return (saved.get("trainer") == "rsl_rl" and saved.get("reward_profile") == FIFTY_HZ
            and saved.get("imitation_mode") == KEEPER_V1
            and saved.get("imitation_controller_sha256") in (_F7AB86C_CONTROLLER, _WIDE_CONTROLLER)
            and saved.get("reward_profile_sha256") == _DEPLOY_REWARD)


def verify_deploy_parent(saved, imitation, reward, location):
    """The prior, scales, 438-D layout, timing and reference must still match."""
    if not is_deploy_parent(saved):
        raise ValueError(f"Unrecognized 50 Hz Keeper parent at {location}")
    controller = saved["imitation_controller_sha256"]
    verify_imitation_identity(saved, dict(imitation, imitation_controller_sha256=controller), location)
    verify_reward_identity(saved, dict(reward, reward_profile_sha256=_DEPLOY_REWARD), location)


def verify_runtime_imitation_identity(saved, expected, location):
    """Return the original identity so cross-file checks stay exact.

    Callers also verify the reward profile and clock against the current code.
    Never use this for comparing two artifacts in the same generation.
    """
    if (saved.get("trainer") == "rsl_rl" and saved.get("reward_profile") == FIFTY_HZ
            and expected.get("imitation_mode") == KEEPER_V1
            and expected.get("imitation_controller_sha256") == _PAYLOAD_CONTROLLER
            and saved.get("imitation_controller_sha256") == _PRE_PAYLOAD_CONTROLLER):
        expected = dict(expected, imitation_controller_sha256=_PRE_PAYLOAD_CONTROLLER)
    if (is_deploy_parent(saved) and expected.get("imitation_mode") == KEEPER_V1
            and expected.get("imitation_controller_sha256") == _WIDE_CONTROLLER
            and saved.get("imitation_controller_sha256") == _F7AB86C_CONTROLLER):
        expected = dict(expected, imitation_controller_sha256=_F7AB86C_CONTROLLER)
    verify_imitation_identity(saved, expected, location)
    return expected
