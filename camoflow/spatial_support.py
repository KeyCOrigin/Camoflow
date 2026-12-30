"""Spatial support for the single-step CamoFlow probability update."""

import torch
from torch.nn import functional as F


def spatial_support_blend(p0, full, alpha=0.9):
    """Gate positive corrections with a 7×7 local maximum on the detector grid."""
    p0 = p0.float()
    delta = full.float() - p0
    support = F.max_pool2d(p0, kernel_size=7, stride=1, padding=3)
    gate = torch.where(delta > 0, support, 1.0)
    return (p0 + alpha * gate * delta).clamp(0, 1)
