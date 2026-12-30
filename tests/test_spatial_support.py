from unittest.mock import Mock

import torch

from camoflow.__main__ import prediction_maps
from camoflow.spatial_support import spatial_support_blend


def test_support_radius_and_negative_update():
    p = torch.zeros(1, 1, 9, 9)
    p[..., 0, 0] = 0.5
    full = torch.ones_like(p)
    full[..., 0, 0] = 0
    result = spatial_support_blend(p, full)
    expected = torch.zeros_like(p)
    expected[..., :4, :4] = 0.45
    expected[..., 0, 0] = 0.05
    torch.testing.assert_close(result, expected)


def test_optional_map_reuses_single_forward():
    p = torch.rand(2, 1, 8, 8)
    full = torch.rand_like(p)
    head = Mock(return_value=(p, full, p + 0.9 * (full - p)))
    default = prediction_maps(head, None, None)
    assert list(default) == ["Frozen", "Full", "Controlled"]
    head.reset_mock()
    maps = prediction_maps(head, None, None, spatial_support=True)
    head.assert_called_once()
    for key in default:
        assert maps[key] is default[key]
    torch.testing.assert_close(maps["Spatial_Support"], spatial_support_blend(p, full))
