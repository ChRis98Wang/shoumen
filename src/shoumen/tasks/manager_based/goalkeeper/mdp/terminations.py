"""Preserve failure and time-limit masks separately for PPO bootstrapping."""


def failed(env):
    return env.action_manager.get_term("legs").finish()[1]


def timed_out(env):
    return env.action_manager.get_term("legs").finish()[2]


def playback_timeout(env):
    from shoumen.sim.low_level import ACTIVE_STEPS, CONTROL_HZ

    _, failure, timeout = env.action_manager.get_term("legs").finish()
    if env.cfg.full_episode:
        return timeout
    finished = env.core._frame - env.core._start >= ACTIVE_STEPS + CONTROL_HZ
    return timeout | (finished & ~failure)
