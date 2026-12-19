import math
import pytest

from vanthex_algorithm.spatial.occupancy3d import OccupancyMap3D


def test_3d_map_integrates_free_ray_and_occupied_endpoint():
    grid = OccupancyMap3D(voxel_size=1.0)
    grid.integrate_ray((0.1, 0.1, 0.1), (2.1, 0.1, 0.1))
    assert grid.probability((0.1, 0.1, 0.1)) < 0.5
    assert grid.probability((1.1, 0.1, 0.1)) < 0.5
    assert grid.probability((2.1, 0.1, 0.1)) > 0.5


def test_3d_map_handles_diagonal_and_negative_coordinates():
    grid = OccupancyMap3D(voxel_size=1.0)
    grid.integrate_ray((-1.5, -1.5, -1.5), (1.5, 1.5, 1.5))
    assert grid.probability((1.5, 1.5, 1.5)) > 0.5
    assert len(grid) >= 2


def test_3d_map_repeated_hits_clamp_log_odds():
    grid = OccupancyMap3D(voxel_size=0.5, max_log_odds=1.0)
    for _ in range(20):
        grid.integrate_ray((0, 0, 0), (1, 1, 1))
    assert grid.cell(grid.world_to_key((1, 1, 1))).log_odds == 1.0


def test_3d_map_point_cloud_export_and_clear():
    grid = OccupancyMap3D(voxel_size=1.0)
    grid.integrate_point_cloud((0.1, 0.1, 0.1), [(1.1, 0.1, 0.1), (0.1, 1.1, 0.1)])
    occupied = grid.occupied_voxels()
    assert len(occupied) == 2
    grid.clear()
    assert len(grid) == 0


@pytest.mark.parametrize("size", [0, -1, math.inf, math.nan])
def test_3d_map_rejects_invalid_voxel_size(size):
    with pytest.raises(ValueError):
        OccupancyMap3D(size)


def test_3d_map_rejects_invalid_threshold():
    with pytest.raises(ValueError):
        OccupancyMap3D().occupied_voxels(1.1)
