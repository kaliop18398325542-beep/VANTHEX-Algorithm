import math
import pytest
from vanthex_algorithm.algorithms.optimization import simulated_annealing
from vanthex_algorithm.algorithms.search import breadth_first_search, dijkstra, a_star
from vanthex_algorithm.algorithms.scoring import minmax_normalize
from vanthex_algorithm.evaluation.metrics import precision_at_k, recall_at_k
from vanthex_algorithm.core.fusion import FeatureSpec, MultiDomainFusion, Signal


def test_annealing_zero_temperature():
    assert simulated_annealing(lambda x: x[0], [0], lambda x, rng: [1],
                               cooling=0.1, iterations=1000) == ([0.0], 0.0)


def test_none_is_a_valid_graph_node():
    assert breadth_first_search({None: [1]}, None, 1) == [None, 1]
    graph = {1: [(None, 1)], None: [(2, 1)]}
    assert dijkstra(graph, 1, 2) == (2, [1, None, 2])
    assert a_star(graph, 1, 2, lambda a, b: 0) == (2, [1, None, 2])


def test_duplicate_retrieval_ids():
    assert recall_at_k({"a"}, ["a", "a"], 2) == 1
    assert precision_at_k({"a"}, ["a", "a"], 2) == 0.5
    with pytest.raises(ValueError):
        recall_at_k(set(), [], 0)


def test_extreme_scales():
    assert minmax_normalize([1e308, math.nextafter(1e308, math.inf)]) == [0, 1]
    features = [FeatureSpec("a", "audio", -1e308, 1e308),
                FeatureSpec("b", "vision", 0, 1)]
    f = MultiDomainFusion(features, {"a": 1e308, "b": 1e308})
    result = f.rank([Signal("x", "a", 0), Signal("x", "b", 0.5)])[0]
    assert result.score == 0.5
    assert result.coverage == 1
