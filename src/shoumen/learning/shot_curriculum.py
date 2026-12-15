"""Prioritize difficult incoming shots without exposing their targets to the policy."""

import torch

from shoumen.soccer.shooting import sample_shots


class ShotCurriculum:
    """Training only. Three goal columns x rolling/low/high x two speed bands."""

    def __init__(self, device):
        self.difficulty = torch.full((18,), 0.5, device=device)
        self.counts = torch.zeros(18, device=device, dtype=torch.long)

    @staticmethod
    def bins(shots):
        y, z = shots.target_yz.unbind(-1)
        column = (y > -.22).long() + (y > .22).long()
        height = (~shots.rolling).long() * (1 + (z > .45).long())
        fast = (-shots.velocity[:, 0] >= 6.).long()
        return column * 6 + height * 2 + fast

    def draw(self, n, generator):
        shots = sample_shots(n * 4, generator=generator)
        bins = self.bins(shots)
        # Each candidate retains at least half its uniform probability.
        weights = self.difficulty[bins].reshape(n, 4).clamp_min(.05)
        probs = .5 * weights / weights.sum(-1, keepdim=True) + .5 / 4
        pick = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        idx = torch.arange(n, device=bins.device) * 4 + pick
        return shots.position[idx], shots.velocity[idx], shots.angular_velocity[idx], bins[idx]

    @torch.no_grad()
    def update(self, bins, completed, failed):
        count = torch.zeros_like(self.counts).scatter_add_(0, bins, completed.long())
        misses = torch.zeros_like(self.difficulty).scatter_add_(0, bins, (completed & failed).float())
        self.counts += count
        self.difficulty.lerp_(misses / count.clamp_min(1), .1 * (count > 0).float())

    def state_dict(self):
        return {"difficulty": self.difficulty, "counts": self.counts}

    def load_state_dict(self, state):
        for key, tensor in self.state_dict().items():
            if tensor.shape != state[key].shape:
                raise ValueError(f"Unexpected curriculum shape for {key}")
            tensor.copy_(state[key])
