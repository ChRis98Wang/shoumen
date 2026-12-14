import pytest
import torch

from shoumen.perception.ego_depth import EGO
from shoumen.perception.tof import RectifiedToF


def test_nominal_axial_depth_preserves_valid_pixels():
    z = torch.rand(2, 190, 288) + 1.
    z[0, 0, :9] = torch.tensor([.25, 6., 0., -.3, .249, 6.01, torch.nan, torch.inf, -torch.inf])
    expected = z.clone()
    expected[0, 0, 2:9] = 0.
    assert torch.equal(RectifiedToF(EGO.intrinsics)(z), expected)
    assert z[0, 0, 6].isnan()


def test_shifted_intrinsics_sample_nearest_without_extending_edges():
    fx, fy, cx, cy = EGO.intrinsics
    align = RectifiedToF((fx, fy, cx + 2.2, cy - 1.7))
    data = torch.rand(2, 190, 288) + 1.
    out = align(data)
    assert torch.equal(out[:, 2:, :-2], data[:, :-2, 2:])
    assert not out[:, :2].any() and not out[:, :, -2:].any()


def test_narrower_horizontal_fov_and_wider_vertical_fov():
    fx, fy, cx, cy = EGO.intrinsics
    align = RectifiedToF((2 * fx, fy / 2, cx, cy))
    data = torch.ones(1, 190, 288)
    data[0, 97, 145] = 3.
    z = align(data)
    assert z[0, 100, 144] == 3.
    assert not z[:, :, :72].any() and not z[:, :, -72:].any()
    assert z[:, :, 72:-72].all()


def test_radial_range_uses_physical_pixel_before_axial_clipping():
    fx, fy, cx, cy = 116., 126., 136.4, 93.7
    v, u = torch.meshgrid(torch.arange(190), torch.arange(288), indexing="ij")
    distance = (1 + ((u - cx) / fx).square() + ((v - cy) / fy).square()).sqrt()
    depth = torch.tensor([.20, 5.75])[:, None, None] * distance
    assert depth[1].max() > 6.
    z = RectifiedToF((fx, fy, cx, cy), radial=True)(depth)
    assert not z[0].any()
    torch.testing.assert_close(z[1], torch.full_like(z[1], 5.75), rtol=0., atol=2e-6)


@pytest.mark.parametrize("k", [
    None, (1, 2, 3), (1, 2, 3, 4, 5), (True, 2, 3, 4), (1, "2", 3, 4),
    (0, 2, 3, 4), (1, -1, 3, 4), (1, 2, -1, 4), (1, 2, 3, 190),
    (torch.nan, 2, 3, 4), (1, torch.inf, 3, 4),
])
def test_reject_invalid_intrinsics(k):
    with pytest.raises(ValueError):
        RectifiedToF(k)


def test_depth_requires_float_metres_and_batch_dimension():
    with pytest.raises(ValueError):
        RectifiedToF(EGO.intrinsics, radial="false")
    align = RectifiedToF(EGO.intrinsics)
    for image in (torch.ones(190, 288), torch.ones(1, 288, 190), torch.ones(1, 190, 288, dtype=torch.uint16)):
        with pytest.raises(ValueError):
            align(image)
