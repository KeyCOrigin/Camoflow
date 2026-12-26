"""CamoFlow head and training loss."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class DepthwiseResidual(nn.Module):
    def __init__(self, channels=48):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.dw = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels, bias=False
        )
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x, temb):
        y = self.act(self.norm(x + temb[:, :, None, None]))
        y = self.pw(self.dw(y))
        return x + y


class FlowHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_proj = nn.Conv2d(64, 32, 1)
        self.mix = nn.Conv2d(48, 48, 3, padding=1)
        self.time_mlp = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 48))
        self.blocks = nn.ModuleList([DepthwiseResidual(48) for _ in range(3)])
        self.out = nn.Conv2d(48, 16, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def time_embedding(t, dim=32):
        half = dim // 2
        freq = torch.exp(
            torch.arange(half, device=t.device, dtype=t.dtype)
            * (-math.log(10000.0) / max(half - 1, 1))
        )
        args = t[:, None] * freq[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    def forward(self, feature, current, t):
        f = self.feature_proj(feature)
        m = F.pixel_unshuffle(current, 4)
        x = self.mix(torch.cat([f, m], 1))
        temb = self.time_mlp(self.time_embedding(t)).to(dtype=x.dtype)
        for block in self.blocks:
            x = block(x, temb)
        return F.pixel_shuffle(self.out(x), 4)


def dice_loss(prob, target):
    inter = (prob * target).flatten(1).sum(1)
    den = prob.flatten(1).sum(1) + target.flatten(1).sum(1)
    return (1 - (2 * inter + 1e-5) / (den + 1e-5)).mean()
