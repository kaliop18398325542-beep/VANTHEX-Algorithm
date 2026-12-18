import math

import pytest

from vanthex_algorithm.spatial.pointcloud import voxel_downsample


def test_voxel_downsample_returns_centroids_and_sorted_voxels():
    points = [
        (1.1, 0.1, 0.1),
        (0.1, 0.1, 0.1),
        (0.3, 0.3, 0.3),
        (1.3, 0.3, 0.3),
    ]
    assert voxel_downsample(points, 1.0) == (
        (0.2, 0.2, 0.2),
        (1.2, 0.2, 0.2),
    )


def test_voxel_downsample_handles_negative_coordinates_with_floor():
    assert voxel_downsample([(-0.1, 0.0, 0.0), (0.1, 0.0, 0.0)], 1.0) == (
        (-0.1, 0.0, 0.0),
        (0.1, 0.0, 0.0),
    )


def test_voxel_downsample_respects_custom_origin():
    points = [(10.1, 5.1, -2.9), (10.2, 5.2, -2.8)]
    result = voxel_downsample(points, 1.0, origin=(10.0, 5.0, -3.0))
    assert len(result) == 1
    assert result[0] == pytest.approx((10.15, 5.15, -2.85))


def test_voxel_downsample_is_deterministic_and_empty_safe():
    points = [(2.1, 0.1, 0.1), (0.1, 0.1, 0.1)]
    assert voxel_downsample(points, 1.0) == voxel_downsample(reversed(points), 1.0)
    assert voxel_downsample([], 0.5) == ()


@pytest.mark.parametrize("size", [0, -1, math.inf, math.nan])
def test_voxel_downsample_rejects_invalid_voxel_size(size):
    with pytest.raises(ValueError):
        voxel_downsample([], size)


@pytest.mark.parametrize(
    "points",
    [
        [(1.0, 2.0)],
        [(1.0, 2.0, math.inf)],
        [(1.0, 2.0, math.nan)],
    ],
)
def test_voxel_downsample_rejects_invalid_points(points):
    with pytest.raises(ValueError):
        voxel_downsample(points, 1.0)


def test_voxel_downsample_rejects_invalid_origin():
    with pytest.raises(ValueError):
        voxel_downsample([], 1.0, origin=(0.0, math.inf, 0.0))
