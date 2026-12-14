"""Single-world reference diagnostics."""

from shoumen.learning.imitation import LEGACY
from shoumen.learning.reward_profiles import GRIP_PROFILES, GRIP_V2, PAPER_V1
from shoumen.sim.low_level import LowLevelEnv


def scalar_skill_env(skill, *, seed, randomize, urdf, imitation_mode=LEGACY,
                     reward_profile=PAPER_V1, sample_gap_commands=True):
    options = dict(seed=seed, randomize=randomize, urdf=urdf, imitation_mode=imitation_mode)
    if reward_profile in GRIP_PROFILES:
        from shoumen.sim.grip_cpu import GripSkillEnv

        return GripSkillEnv(skill, sample_gap_commands=sample_gap_commands, prepared=reward_profile == GRIP_V2, **options)
    return LowLevelEnv(skill, **options)
