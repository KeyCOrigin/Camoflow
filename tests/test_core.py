import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from camoflow.core import FeatureAdapter, FlowHead, controlled_update, full_update


def test_flow_head_and_updates_are_single_step_compatible():
    head = FlowHead().eval()
    feature = torch.randn(1, 64, 96, 96)
    p0 = torch.rand(1, 1, 384, 384)
    velocity = head(feature, p0, torch.zeros(1))
    assert velocity.shape == p0.shape
    assert torch.isfinite(velocity).all()
    full = full_update(p0, velocity)
    controlled = controlled_update(p0, velocity, 0.9)
    assert torch.allclose(controlled, p0 + 0.9 * (full - p0))
    assert torch.allclose(controlled_update(p0, velocity, 0.0), p0)
    assert torch.allclose(controlled_update(p0, velocity, 1.0), full)


def test_sinet_feature_adapter_uses_the_flow_grid():
    adapter = FeatureAdapter(32)
    feature = torch.randn(1, 32, 44, 44)
    result = adapter(feature, (88, 88))
    assert result.shape == (1, 64, 88, 88)
    assert torch.isfinite(result).all()
