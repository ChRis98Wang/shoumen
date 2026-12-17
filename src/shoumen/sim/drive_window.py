"""Training-only physical evidence from one complete policy interval."""

import torch


class DriveWindow:
    """Count PD limit occupancy and simultaneous support without a GPU sync."""

    def __init__(self, effort, velocity, num_envs, substeps):
        self.effort, self.velocity, self.substeps = effort, velocity, substeps
        self.counts = effort.new_zeros((3, num_envs))
        self.commands = self.contacts = 0

    def command(self, torque, dq):
        # A command exactly on the limit also uses all available headroom.
        self.counts[0].add_((torque.abs() >= self.effort).sum(1, dtype=torch.float32))
        self.counts[1].add_((dq.abs() >= self.velocity).sum(1, dtype=torch.float32))
        self.commands += 1

    def contact(self, loaded):
        self.counts[2].add_(loaded.all(dim=1))
        self.contacts += 1

    def fractions(self):
        if self.commands != self.substeps or self.contacts != self.substeps:
            raise RuntimeError("Incomplete 500 Hz PD / support measurements for Keeper reward")
        denom = self.substeps * self.effort.numel()
        return self.counts[0] / denom, self.counts[1] / denom, self.counts[2] / self.substeps
