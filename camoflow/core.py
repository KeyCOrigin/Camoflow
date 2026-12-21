"""The FlowHead used by the final Exp13-Exp15 CamoFlow runs."""
from __future__ import annotations

import math
import io
import zipfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseResidual(nn.Module):
    def __init__(self, channels: int = 48):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        y = self.act(self.norm(x + temb[:, :, None, None]))
        return x + self.pw(self.dw(y))


class FlowHead(nn.Module):
    """Single-step conditional velocity field with 4x mask pixel unshuffle."""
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
    def time_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
        half = dim // 2
        freq = torch.exp(torch.arange(half, device=t.device, dtype=t.dtype) *
                         (-math.log(10000.0) / max(half - 1, 1)))
        args = t[:, None] * freq[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    def forward(self, feature: torch.Tensor, current: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        feature_grid = self.feature_proj(feature)
        mask_grid = F.pixel_unshuffle(current, 4)
        x = self.mix(torch.cat([feature_grid, mask_grid], dim=1))
        temb = self.time_mlp(self.time_embedding(t)).to(dtype=x.dtype)
        for block in self.blocks:
            x = block(x, temb)
        return F.pixel_shuffle(self.out(x), 4)


class FeatureAdapter(nn.Module):
    """Channel projection used for SINet-V2 and CamoDiffusion features."""
    def __init__(self, input_channels: int):
        super().__init__()
        self.project = nn.Conv2d(input_channels, 64, 1)

    def forward(self, feature: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        feature = self.project(feature)
        if feature.shape[-2:] != target_size:
            feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
        return feature


def full_update(p0: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    return (p0 + velocity).clamp(0.0, 1.0)


def controlled_update(p0: torch.Tensor, velocity: torch.Tensor, alpha: float = 0.9) -> torch.Tensor:
    full = full_update(p0, velocity)
    return p0 + alpha * (full - p0)


def dice_loss(prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    intersection = (prob * target).flatten(1).sum(1)
    denominator = prob.flatten(1).sum(1) + target.flatten(1).sum(1)
    return (1.0 - (2 * intersection + 1e-5) / (denominator + 1e-5)).mean()


def load_refiner(checkpoint, detector_id, device):
    """Load a trained FlowHead and its detector-specific projection."""
    checkpoint = Path(checkpoint)
    if checkpoint.suffix.lower() == ".zip":
        with zipfile.ZipFile(checkpoint) as archive:
            payload = archive.read("checkpoint_epoch10.pth")
        state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    head = FlowHead().to(device).eval()
    head.load_state_dict(state["head"] if "head" in state else state["model"], strict=True)
    adapter = None
    if detector_id == "camodiffusion":
        adapter = nn.Conv2d(32, 64, 1).to(device).eval()
    elif detector_id == "sinet_v2":
        adapter = FeatureAdapter(32).to(device).eval()
    if adapter is not None:
        adapter.load_state_dict(state["adapter"], strict=True)
    elif state.get("adapter") is not None:
        raise ValueError("This detector does not use a standalone feature adapter")
    return head, adapter


def refine(head, adapter, feature, p0):
    if isinstance(adapter, FeatureAdapter):
        feature = adapter(feature, (p0.shape[-2] // 4, p0.shape[-1] // 4))
    elif adapter is not None:
        feature = adapter(feature)
    velocity = head(feature, p0, p0.new_zeros(len(p0)))
    full = full_update(p0, velocity)
    return full, p0 + 0.9 * (full - p0)
