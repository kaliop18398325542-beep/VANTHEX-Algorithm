import pytest

from vanthex_algorithm.spatial import GridCell, OccupancyGrid2D


def test_world_grid_round_trip_uses_cell_centers():
    grid = OccupancyGrid2D(10, 8, 0.5, origin_x=-1.0, origin_y=2.0)
    cell = grid.world_to_grid(-0.1, 3.1)
    assert cell == GridCell(1, 2)
    assert grid.world_to_grid(*grid.grid_to_world(cell)) == cell


def test_ray_marks_free_path_and_occupied_endpoint():
    grid = OccupancyGrid2D(8, 8, 1.0)
    cells = grid.update_ray((0.5, 0.5), (3.5, 0.5), hit=True)
    assert cells == (GridCell(0, 0), GridCell(1, 0), GridCell(2, 0), GridCell(3, 0))
    assert grid.probability(GridCell(0, 0)) < 0.5
    assert grid.probability(GridCell(3, 0)) > 0.5


def test_miss_ray_marks_endpoint_free():
    grid = OccupancyGrid2D(8, 8, 1.0)
    grid.update_ray((0.5, 0.5), (2.5, 0.5), hit=False)
    assert grid.probability(GridCell(2, 0)) < 0.5


def test_evidence_is_clamped():
    grid = OccupancyGrid2D(2, 2, 1.0)
    cell = GridCell(0, 0)
    for _ in range(100):
        grid.update(cell, occupied=True)
    assert grid.probability(cell) <= 0.98
    for _ in range(200):
        grid.update(cell, occupied=False)
    assert grid.probability(cell) >= 0.02


def test_out_of_bounds_and_invalid_parameters():
    grid = OccupancyGrid2D(2, 2, 1.0)
    with pytest.raises(IndexError):
        grid.probability(GridCell(2, 0))
    with pytest.raises(ValueError):
        grid.world_to_grid(float("nan"), 0)
    with pytest.raises(ValueError):
        OccupancyGrid2D(2, 2, 0)
    with pytest.raises(ValueError):
        grid.update_ray((-0.5, 0.5), (1.5, 0.5))
