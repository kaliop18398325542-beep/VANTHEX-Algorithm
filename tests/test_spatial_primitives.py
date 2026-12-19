import random

import pytest

from vanthex_algorithm.spatial import MultiNeighborKDTree3D as KDTree3D, OccupancyGrid3D, voxel_downsample


def test_voxel_downsample_returns_centroids_in_stable_order():
    points = [(0.1, 0.1, 0.1), (0.2, 0.2, 0.2), (1.1, 0.1, 0.1)]
    actual = voxel_downsample(points, 1.0)
    assert actual[0] == pytest.approx((0.15, 0.15, 0.15))
    assert actual[1] == pytest.approx((1.1, 0.1, 0.1))


def test_kdtree_matches_bruteforce_on_seeded_points():
    rng = random.Random(73)
    points = [(rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-5, 5)) for _ in range(80)]
    tree = KDTree3D(points)
    target = (0.2, -0.7, 1.3)
    expected = sorted(
        ((index, sum((point[axis] - target[axis]) ** 2 for axis in range(3)))
         for index, point in enumerate(points)),
        key=lambda item: (item[1], item[0]),
    )[:7]
    actual = tree.query(target, k=7)
    assert [index for index, _ in actual] == [index for index, _ in expected]
    assert [distance for _, distance in actual] == pytest.approx(
        [distance for _, distance in expected]
    )


def test_kdtree_empty_and_invalid_k():
    assert KDTree3D([]).query((0, 0, 0)) == []
    with pytest.raises(ValueError):
        KDTree3D([(0, 0, 0)]).query((0, 0, 0), k=0)


def test_occupancy_grid_fuses_log_odds_and_clamps():
    grid = OccupancyGrid3D(0.5)
    point = (0.1, 0.1, 0.1)
    assert grid.probability(point) == pytest.approx(0.5)
    grid.update(point, 0.8)
    assert grid.probability(point) == pytest.approx(0.8)
    assert grid.is_occupied(point)
    for _ in range(20):
        grid.update(point, 0.99)
    assert grid.probability(point) < 1.0
    assert grid.observed_cell_count == 1


def test_spatial_primitives_validate_geometry():
    with pytest.raises(ValueError):
        voxel_downsample([(float("nan"), 0, 0)], 1)
    with pytest.raises(ValueError):
        KDTree3D([(0, 0, 0)]).query((0, 0, 0), k=-1)
    with pytest.raises(ValueError):
        OccupancyGrid3D(0).cell_index((0, 0, 0))
