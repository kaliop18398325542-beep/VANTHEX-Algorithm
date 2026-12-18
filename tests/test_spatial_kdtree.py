import random
import pytest

from vanthex_algorithm.spatial.kdtree import KDTree3D


def test_kdtree_matches_brute_force_reference():
    rng = random.Random(17)
    points = [(rng.uniform(-10, 10), rng.uniform(-10, 10), rng.uniform(-10, 10))
              for _ in range(150)]
    tree = KDTree3D(points)
    for _ in range(40):
        query = (rng.uniform(-12, 12), rng.uniform(-12, 12), rng.uniform(-12, 12))
        expected = min(enumerate(points),
                       key=lambda item: (sum((query[i] - item[1][i]) ** 2 for i in range(3)),
                                         item[0]))
        index, point, distance = tree.query(query)
        assert index == expected[0]
        assert point == expected[1]
        assert distance == pytest.approx(sum((query[i] - point[i]) ** 2 for i in range(3)) ** 0.5)


def test_kdtree_resolves_equal_distance_by_original_index():
    tree = KDTree3D([(1, 0, 0), (-1, 0, 0), (0, 2, 0)])
    assert tree.query((0, 0, 0))[0] == 0


def test_kdtree_rejects_empty_cloud_and_invalid_query():
    with pytest.raises(ValueError):
        KDTree3D([])
    tree = KDTree3D([(0, 0, 0)])
    with pytest.raises(ValueError):
        tree.query((0, float("inf"), 0))


def test_kdtree_handles_duplicate_points():
    tree = KDTree3D([(1, 2, 3), (1, 2, 3), (4, 5, 6)])
    assert tree.query((1, 2, 3)) == (0, (1.0, 2.0, 3.0), 0.0)
