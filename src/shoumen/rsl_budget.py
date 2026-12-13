"""Stop targets for native RSL-RL skill training."""


PAPER_STEPS_PER_SKILL = 1_000_000_000


def resolve_target(total_updates, steps_per_skill):
    if total_updates is not None and steps_per_skill is not None:
        raise ValueError("Choose either --steps-per-skill or --total-updates")
    if total_updates is None and steps_per_skill is None:
        steps_per_skill = PAPER_STEPS_PER_SKILL
    target = steps_per_skill if total_updates is None else total_updates
    if type(target) is not int or target < 1:
        raise ValueError("The training target must be a positive integer")
    return total_updates, steps_per_skill


def active_lanes(lanes, *, total_updates, steps_per_skill):
    if steps_per_skill is not None:
        return [lane for lane in lanes if lane.sample_steps < steps_per_skill]
    updates = min(lane.updates for lane in lanes)
    return [lane for lane in lanes if lane.updates == updates < total_updates]
