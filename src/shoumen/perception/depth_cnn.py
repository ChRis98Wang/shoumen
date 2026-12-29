"""Single-channel 10 Hz depth features. No RGB, semantic IDs or simulator poses."""

import torch
from torch import nn
from torch.nn import functional as F

from shoumen.perception.ego_depth import DepthBallDetector, EGO

ENCODER_PROTOCOL = "axial-depth-heatmap-v1"
POOL32_PROTOCOL = "axial-depth-min32-heatmap-v2"
CNN_PROTOCOL = "relative-grip-cnn-v4"
WALKER_SUPERVISION = "head-occlusion-v1"
CHANNELS = 16
STRIDE = 4
GRID = (48, 72)
SMALL = (32, 32)


def walker_metadata(*sources):
    """Only mark fresh walking data and verified derivatives with the current training recipe."""
    from shoumen.soccer.shooting import GOAL_HEIGHT, GOAL_WIDTH

    fields = dict(walker_supervision=WALKER_SUPERVISION, goal_width_m=GOAL_WIDTH, goal_height_m=GOAL_HEIGHT)
    if any(source.get(k) != v for source in sources for k, v in fields.items()):
        raise ValueError("Recollect --walking-people data for the current goal and head/occlusion supervision")
    return fields


def prepool_depth(depth):
    """B1HW metres -> B1x32x32 nearest valid foreground, before any convolution."""
    if depth.ndim != 4 or depth.shape[1:] != (1, EGO.height, EGO.width):
        raise ValueError("Expected raw [N,1,190,288] depth")
    valid = torch.isfinite(depth) & (depth >= .25) & (depth <= 6.)
    nearest = -F.adaptive_max_pool2d(torch.where(valid, -depth, -torch.inf), SMALL)
    return torch.where(nearest.isfinite(), nearest, 0.)


def map_pixel(u, v, pooled):
    """Convert native pixel centres to the actual CNN feature grid."""
    if pooled:
        col = ((2*u + 1)*SMALL[1]) // (2*EGO.width)
        row = ((2*v + 1)*SMALL[0]) // (2*EGO.height)
        return col, row
    return ((u + 2) // STRIDE).clamp_max(GRID[1]-1), ((v + 2) // STRIDE).clamp_max(GRID[0]-1)



class DepthCNN(nn.Module):
    """Keep the 32x32 grid throughout. Also support loading earlier native-resolution weights."""

    def __init__(self, *, pooled=True):
        super().__init__()
        self.pooled = pooled
        self.input_hw = SMALL if pooled else (EGO.height, EGO.width)
        self.output_hw = SMALL if pooled else GRID
        self.protocol = POOL32_PROTOCOL if pooled else ENCODER_PROTOCOL

        def block(i, o, k=3, stride=1, dilation=1):
            return nn.Sequential(
                nn.Conv2d(i, o, k, stride, (k//2)*dilation, dilation=dilation, bias=False),
                nn.BatchNorm2d(o), nn.SiLU(),
            )

        first = (block(1, 8), block(8, 16)) if pooled else (block(1, 8, 5, 2), block(8, 16, 3, 2))
        self.features = nn.Sequential(*first, block(16, 24),
                                      block(24, 24, dilation=1 if pooled else 2), block(24, CHANNELS))
        self.heatmap = nn.Conv2d(CHANNELS, 1, 1)

    def prepare(self, depth):
        return prepool_depth(depth) if self.pooled else depth

    def forward(self, depth):
        if depth.ndim != 4 or depth.shape[1:] != (1, *self.input_hw):
            raise ValueError(f"Expected single-channel CNN input of size {self.input_hw}")
        depth = torch.where(torch.isfinite(depth) & (depth > 0.), depth.clamp_max(6.), 0.)
        features = self.features(depth / 3.)
        return self.heatmap(features).squeeze(1), features


class NeuralBallDetector:
    """CNN proposals are mandatory. Geometry refines their depth and rejects false positives."""

    def __init__(self, model, threshold):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Freeze the trained depth CNN before using it for rollouts")
        if not 0. < threshold < 1.:
            raise ValueError("Invalid CNN confidence threshold")
        self.model = model
        self.threshold = float(threshold)
        self.geometry = DepthBallDetector(next(model.parameters()).device)

    @torch.no_grad()
    def __call__(self, depth):
        z = torch.where(torch.isfinite(depth) & (depth > 0), depth, 0.)
        logits, spatial = self.model(self.model.prepare(z.unsqueeze(1)))
        heatmap = logits.sigmoid()
        grid_x, grid_y = map_pixel(self.geometry.u, self.geometry.v, self.model.pooled)
        u, v, front, candidate = self.geometry._seed(z, heatmap[:, grid_y, grid_x], self.threshold)
        point, valid = self.geometry.fit(z, u, v, front, candidate)
        col, row = map_pixel(u, v, self.model.pooled)
        cell = row * spatial.shape[-1] + col
        feature = spatial.flatten(2).gather(2, cell[:, None].expand(-1, CHANNELS, 1)).squeeze(-1)
        feature = (feature * .5).tanh()
        return point, valid, torch.where(valid[:, None], feature, 0.)


def load_detector(payload, device, calibration):
    """Validate the deployed CNN and keep training-time batch statistics fixed."""
    if payload.get("protocol") not in (POOL32_PROTOCOL, ENCODER_PROTOCOL) or payload.get("calibration_sha256") != calibration:
        raise ValueError("Missing or incompatible CNN and camera calibration")
    with torch.random.fork_rng(devices=[]):
        model = DepthCNN(pooled=payload["protocol"] == POOL32_PROTOCOL)
    model.load_state_dict(payload["model"], strict=True)
    if not all(t.isfinite().all() for t in model.state_dict().values()):
        raise ValueError("Nonfinite CNN weights or normalization statistics")
    model.eval().requires_grad_(False).to(device=device, memory_format=torch.channels_last)
    return NeuralBallDetector(model, payload["threshold"])
