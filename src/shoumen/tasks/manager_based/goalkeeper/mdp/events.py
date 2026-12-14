"""Configure solver contacts before initialization and reset only selected lanes."""


def prepare_physx_contacts(env, env_ids):
    from shoumen.sim.physx_feedback import prepare_contact_reporting

    prepare_contact_reporting(env.scene)


def reset_robot(env, env_ids):
    env.body.reset(env.lane_ids(env_ids), seed=env._reset_seed)
