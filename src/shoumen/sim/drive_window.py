"""Training-only physical evidence from one complete policy interval."""

import torch

from shoumen.timing import PHYSICS_HZ


class DriveWindow:
    """Sample every PD tick. Only the consecutive per-joint counts cross windows."""

    def __init__(self, effort, velocity, num_envs, substeps, streaks=None):
        self.effort, self.velocity, self.substeps = effort, velocity, substeps
        self.counts = effort.new_zeros((4, num_envs))
        self.streaks = (effort.new_zeros((2, num_envs, effort.numel())) if streaks is None else streaks)
        self.peak = torch.zeros_like(self.streaks)
        self.commands = self.contacts = self.slip_samples = 0

    def command(self, torque, dq):
        # Keep torque and velocity separate. A clip on a different axis never
        # extends a streak. Include only ticks measured within this window in peak.
        hit = torch.stack((torque.abs() >= self.effort, dq.abs() >= self.velocity))
        self.counts[:2].add_(hit.sum(2, dtype=torch.float32))
        self.streaks.add_(1).mul_(hit)
        torch.maximum(self.peak, self.streaks, out=self.peak)
        self.commands += 1

    def contact(self, loaded):
        self.counts[2].add_(loaded.all(dim=1))
        self.contacts += 1

    def slip(self, speed_mps):
        self.counts[3].add_(speed_mps)
        self.slip_samples += 1

    def fractions(self):
        if self.commands != self.substeps or self.contacts != self.substeps:
            raise RuntimeError("Incomplete 500 Hz PD / support measurements for Keeper reward")
        denom = self.substeps * self.effort.numel()
        return self.counts[0] / denom, self.counts[1] / denom, self.counts[2] / self.substeps

    def diagnostics(self):
        # These are new allocations. The native environment can immediately
        # clear the carried counts of an auto-reset lane without corrupting info.
        torque, speed = self.peak.amax(2).mul_(1000 / PHYSICS_HZ)
        info = dict(grip_torque_streak_ms=torque, grip_speed_streak_ms=speed)
        if self.slip_samples:
            if self.slip_samples != self.substeps:
                raise RuntimeError("Incomplete front-foot slip measurements")
            info["grip_front_slip_mps"] = self.counts[3] / self.substeps
        return info
