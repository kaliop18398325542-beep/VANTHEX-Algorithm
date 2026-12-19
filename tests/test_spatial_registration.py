import math
import pytest

from vanthex_algorithm.spatial.registration import nearest_neighbor, icp_point_to_point


def test_nearest_neighbor_returns_index_point_and_distance():
    assert nearest_neighbor((0, 0, 0), [(2, 0, 0), (1, 0, 0), (-1, 0, 0)]) == (
        1, (1.0, 0.0, 0.0), 1.0
    )


def test_nearest_neighbor_ties_keep_first():
    assert nearest_neighbor((0, 0, 0), [(1, 0, 0), (-1, 0, 0)])[0] == 0


def test_icp_recovers_translation_on_asymmetric_cloud():
    source = [(0, 0, 0), (2, 0, 0), (0, 3, 0), (0, 0, 4), (1, 1, 1)]
    target = [(x + 0.2, y - 0.1, z + 0.3) for x, y, z in source]
    result = icp_point_to_point(source, target, max_iterations=30)
    assert result["fitness"] == 1.0
    assert result["rmse"] < 1e-6
    assert result["translation"] == pytest.approx((0.2, -0.1, 0.3), abs=1e-5)


def test_icp_recovers_small_rotation_and_translation():
    source = [(0, 0, 0), (2, 0, 0), (0, 3, 0), (0, 0, 4), (1, 2, 3), (-1, 1, 2)]
    angle = 0.12
    c, s = math.cos(angle), math.sin(angle)
    target = [(c*x - s*y + 0.1, s*x + c*y - 0.2, z + 0.05) for x, y, z in source]
    result = icp_point_to_point(source, target, max_iterations=60)
    assert result["fitness"] == 1.0
    assert result["rmse"] < 1e-5


def test_icp_rejects_invalid_parameters_and_insufficient_matches():
    with pytest.raises(ValueError):
        icp_point_to_point([(0, 0, 0)], [(0, 0, 0)], max_iterations=0)
    result = icp_point_to_point([(0, 0, 0), (1, 0, 0)], [(10, 0, 0)], max_correspondence_distance=0.1)
    assert result["fitness"] == 0.0
    assert math.isinf(result["rmse"])
