"""Score T1 video-reference counterexamples and a fully stationary episode."""

import numpy as np
import torch

from shoumen.assets.t1_body import BASE_HEIGHT_M, STANDING
from shoumen.learning.imitation import VIDEO_V1
from shoumen.learning.motion import (
    DIVE, JUMP, LEG_VELOCITY_LIMIT, SIDESTEP, SKILL_NAMES, bezier, decode_curve, reference,
)
from shoumen.learning.rewards import ControlRewardConfig, control_reward
from shoumen.learning.video_motion import KEYFRAMES, REFERENCE_FINGERPRINT, SOURCE_URL, sample
from shoumen.sim.low_level import (
    ACTIVE_STEPS, CONTROL_HZ, EPISODE_STEPS, QUALITY_FIRST_STEP, QUALITY_LAST_STEP,
)


STAND_Q = np.array(STANDING)
STAND_RPY = np.zeros(3)
FRONT_TOE_CENTERS = np.array([[0.1705, 0.16615, 0.0314], [0.1705, -0.16615, 0.0314]])
PHASES = np.arange(1, ACTIVE_STEPS + 1) / ACTIVE_STEPS
EVENTS = {
    SIDESTEP: ("sweep_lead_toe", "plant_lead_toe"),
    DIVE: ("rear_support_nose_up", "block_low_with_both_front_toes"),
    JUMP: ("intercept_high_with_both_front_toes", "apex"),
}
VIDEO = ControlRewardConfig(imitation_mode=VIDEO_V1)
LEGACY = ControlRewardConfig()


def poses(skill, side, phases, *, video=True):
    sampler = sample if video else reference
    keys = [sampler(skill, side, phase, STAND_Q, BASE_HEIGHT_M, STAND_RPY)[:3] for phase in phases]
    return tuple(np.stack(values) for values in zip(*keys, strict=True))


def reward(measured, target, active, *, cfg=VIDEO, recovery_quality=None, toes=None):
    n = len(active)
    xyz = np.zeros((n, 3))
    toe, desired_toe, desired_velocity = (xyz, xyz, xyz) if toes is None else toes
    q, height, rpy = measured
    ref_q, ref_height, ref_rpy = target
    values = dict(
        toe_position=toe, desired_toe_position=desired_toe, toe_velocity=xyz, desired_toe_velocity=desired_velocity,
        joint_position=q, reference_joint_position=ref_q, base_height=height, reference_base_height=ref_height,
        base_orientation_rpy=rpy, reference_base_orientation_rpy=ref_rpy,
        base_angular_velocity=xyz, base_angular_acceleration=xyz, joint_torque=np.zeros((n, 12)),
    )
    return control_reward(
        **{name: torch.as_tensor(value) for name, value in values.items()},
        cfg=cfg, skill_active=torch.as_tensor(active),
        recovery_quality=None if recovery_quality is None else torch.as_tensor(recovery_quality),
    )


def counterexamples(skill, side, phases):
    target = poses(skill, side, phases)
    q, height, rpy = target
    standing = poses(skill, side, np.zeros_like(phases))
    locked_pitch = rpy.copy()
    locked_pitch[:, 1] = STAND_RPY[1]
    active = np.ones(len(phases), dtype=bool)
    cases = {
        "match": target,
        "still": standing,
        "frozen": poses(skill, side, np.full_like(phases, 0.2)),
        "late": poses(skill, side, np.maximum(0.0, phases - 4 / ACTIVE_STEPS)),
        "mirrored": poses(skill, -side, phases),
        "locked pitch": (q, height, locked_pitch),
        "both withdrawn": (np.column_stack((standing[0][:, :6], q[:, 6:])), height, rpy),
        "only LF": (np.column_stack((q[:, :3], standing[0][:, 3:6], q[:, 6:])), height, rpy),
        "only RF": (np.column_stack((standing[0][:, :3], q[:, 3:])), height, rpy),
        "pitch only": (standing[0], height, rpy),
    }
    return {name: reward(measured, target, active).imitation.numpy() for name, measured in cases.items()}


def stationary_episode(skill, side):
    wait = 15
    recover = EPISODE_STEPS - wait - ACTIVE_STEPS
    phases = np.concatenate((np.zeros(wait), PHASES, np.ones(recover)))
    active = (np.arange(EPISODE_STEPS) >= wait) & (np.arange(EPISODE_STEPS) < wait + ACTIVE_STEPS)
    recovery = np.arange(EPISODE_STEPS) >= wait + ACTIVE_STEPS
    coefficients = np.zeros(12)
    coefficients[4] = 1e-6 * side
    _, curve = decode_curve(skill, coefficients, FRONT_TOE_CENTERS)
    toe = np.broadcast_to(curve[0], (EPISODE_STEPS, 3)).copy()
    desired_toe, desired_velocity = toe.copy(), np.zeros_like(toe)
    desired_toe[active], desired_velocity[active] = bezier(curve, PHASES)
    toes = toe, desired_toe, desired_velocity
    standing = poses(skill, side, np.zeros_like(phases))
    target = poses(skill, side, phases)
    former = reward(standing, poses(skill, side, phases, video=False), active, cfg=LEGACY, toes=toes)
    video = reward(standing, target, active, toes=toes)
    quality = float(video.imitation[wait + QUALITY_FIRST_STEP - 1:wait + QUALITY_LAST_STEP].mean())
    recovery_multiplier = np.ones(EPISODE_STEPS)
    recovery_multiplier[recovery] = quality
    video_recovery = reward(standing, target, active, toes=toes, recovery_quality=recovery_multiplier)
    results = (former, video, video_recovery)
    returns = [float(score.total.sum()) for score in results]
    recovery_returns = [float(score.total[recovery].sum()) for score in results]
    return quality, returns, recovery_returns


def main():
    print(f"Author video reference {SOURCE_URL}")
    print(f"Reference fingerprint {REFERENCE_FINGERPRINT}")
    print("\nMean imitation over the 15 active windows")
    names = ("match", "still", "frozen", "late", "mirrored", "locked pitch", "both withdrawn", "only LF", "only RF", "pitch only")
    headers = "\t".join(names)
    print(f"skill\tside\t{headers}")
    for skill in EVENTS:
        for side in (1, -1):
            scores = counterexamples(skill, side, PHASES)
            print(f"{SKILL_NAMES[skill]}\t{side:+d}\t" + "\t".join(f"{scores[name].mean():.4f}" for name in names))

    print("\nImitation and maximum joint speed at annotated video poses")
    print(f"skill\tside\tevent\tphase\tframe\tpitch rad\tjoint rad/s\t{headers}")
    # The centered joint difference spans one 30 Hz window in the 0.5 s reference.
    for skill, events in EVENTS.items():
        keys = {key.event: key for key in KEYFRAMES[skill]}
        for side in (1, -1):
            for event in events:
                key = keys[event]
                phases = np.array([key.phase])
                scores = counterexamples(skill, side, phases)
                before, after = poses(skill, side, key.phase + np.array([-1, 1]) / (2 * ACTIVE_STEPS))[0]
                speed = np.max(np.abs(after - before)) * CONTROL_HZ
                values = "\t".join(f"{scores[name][0]:.4f}" for name in names)
                print(f"{SKILL_NAMES[skill]}\t{side:+d}\t{key.event}\t{key.phase:.2f}\t{key.source_frame}\t"
                      f"{key.base_rpy_offset[1]:.3f}\t{speed:.2f}\t{values}")

    print(f"\nMaximum reference joint speed over the full skill in rad/s, URDF limit {LEG_VELOCITY_LIMIT}")
    print("skill\tside\t30 Hz difference\tdense difference")
    for skill in EVENTS:
        for side in (1, -1):
            speeds = []
            for intervals in (ACTIVE_STEPS, 1000):
                joint_position = poses(skill, side, np.linspace(0.0, 1.0, intervals + 1))[0]
                speed = np.max(np.abs(np.diff(joint_position, axis=0))) * CONTROL_HZ * intervals / ACTIVE_STEPS
                speeds.append(speed)
            print(f"{SKILL_NAMES[skill]}\t{side:+d}\t{speeds[0]:.3f}\t{speeds[1]:.3f}")

    print("\nSame stationary measurements for 15 waiting, 15 active, and 270 recovery windows")
    print("Nominal stance and toe anchors, nominal Bézier commands, zero measured velocities and torques")
    print("Each return is followed by its recovery-window contribution in parentheses")
    print("skill\tside\trecovery quality\tlegacy\tvideo active only\tvideo with recovery scaling")
    for skill in EVENTS:
        for side in (1, -1):
            quality, returns, recovery = stationary_episode(skill, side)
            values = "\t".join(f"{total:.3f} ({tail:.3f})" for total, tail in zip(returns, recovery, strict=True))
            print(f"{SKILL_NAMES[skill]}\t{side:+d}\t{quality:.4f}\t{values}")


if __name__ == "__main__":
    main()
