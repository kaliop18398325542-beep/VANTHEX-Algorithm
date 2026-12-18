import random
import math
import pytest
from vanthex_algorithm import (
    Candidate, Task, rank_candidates, decide, topological_plan, BM25Index,
    minmax_normalize, softmax, pareto_front, update_preference_weights,
    breadth_first_search, depth_first_search, dijkstra, a_star,
    bellman_ford, floyd_warshall, UnionFind, matrix_multiply,
    solve_linear_system, gradient_descent, simulated_annealing,
)

def test_ranking_is_deterministic():
    items = [Candidate("b", {"quality": 0.8}), Candidate("a", {"quality": 0.8})]
    assert [x.id for x, _ in rank_candidates(items, {"quality": 1})] == ["a", "b"]

def test_topological_plan():
    tasks = [Task("c", ("b",)), Task("a"), Task("b", ("a",))]
    assert topological_plan(tasks) == ["a", "b", "c"]

def test_cycle_rejected():
    with pytest.raises(ValueError):
        topological_plan([Task("a", ("b",)), Task("b", ("a",))])

def test_bm25_search():
    index = BM25Index([("a", "memory retrieval system"), ("b", "image processing")])
    assert index.search("memory retrieval")[0][0] == "a"

def test_minmax_normalize_constant_and_range():
    assert minmax_normalize([4, 4]) == [0.5, 0.5]
    assert minmax_normalize([2, 4, 6]) == pytest.approx([0.0, 0.5, 1.0])

def test_softmax_probability_distribution():
    probs = softmax([1.0, 2.0, 3.0])
    assert sum(probs) == pytest.approx(1.0)
    assert probs[2] > probs[1] > probs[0]

def test_softmax_rejects_invalid_temperature():
    with pytest.raises(ValueError):
        softmax([1, 2], temperature=0)

def test_pareto_front():
    points = {"a": {"quality": 5, "cost": 5},
              "b": {"quality": 7, "cost": 4},
              "c": {"quality": 8, "cost": 7}}
    assert pareto_front(points, maximize={"quality": True, "cost": False}) == ["b", "c"]

def test_pairwise_feedback_update():
    updated = update_preference_weights(
        {"speed": 0.0, "quality": 0.0},
        {"speed": 0.2, "quality": 0.9},
        {"speed": 0.8, "quality": 0.1},
        learning_rate=0.2,
    )
    assert updated["quality"] > updated["speed"]

def test_bfs_shortest_unweighted_path():
    graph = {"s": ["a", "b"], "a": ["g"], "b": ["g"]}
    assert breadth_first_search(graph, "s", "g") == ["s", "a", "g"]

def test_dijkstra_and_astar():
    graph = {"s": [("a", 2), ("b", 5)], "a": [("g", 2)], "b": [("g", 1)]}
    assert dijkstra(graph, "s", "g") == (4.0, ["s", "a", "g"])
    assert a_star(graph, "s", "g", lambda n, goal: 0) == (4.0, ["s", "a", "g"])

def test_dijkstra_rejects_negative_edge():
    with pytest.raises(ValueError):
        dijkstra({"s": [("g", -1)]}, "s", "g")

def test_matrix_multiply():
    assert matrix_multiply([[1, 2], [3, 4]], [[2], [1]]) == [[4.0], [10.0]]

def test_gaussian_elimination_with_pivoting():
    assert solve_linear_system([[0, 2], [1, 1]], [4, 3]) == pytest.approx([1, 2])

def test_singular_system_rejected():
    with pytest.raises(ValueError):
        solve_linear_system([[1, 2], [2, 4]], [1, 2])

def test_gradient_descent_quadratic():
    point, value, _ = gradient_descent(
        lambda x: (x[0] - 3) ** 2,
        lambda x: [2 * (x[0] - 3)],
        [0.0], learning_rate=0.1, iterations=300,
    )
    assert point[0] == pytest.approx(3, abs=1e-4)
    assert value < 1e-7

def test_simulated_annealing_is_reproducible():
    neighbor = lambda x, rng: [x[0] + rng.uniform(-1, 1)]
    a = simulated_annealing(lambda x: (x[0] - 2) ** 2, [0], neighbor, seed=7)
    b = simulated_annealing(lambda x: (x[0] - 2) ** 2, [0], neighbor, seed=7)
    assert a == b


def test_dijkstra_rejects_negative_edge_even_if_target_is_direct():
    graph = {"s": [("g", 1)], "unused": [("x", -1)]}
    with pytest.raises(ValueError):
        dijkstra(graph, "s", "g")


def test_linear_solver_is_scale_aware():
    solution = solve_linear_system([[1e-20, 0], [0, 2e-20]], [3e-20, 8e-20])
    assert solution == pytest.approx([3, 4])


def test_matrix_multiply_rejects_non_finite_values():
    with pytest.raises(ValueError):
        matrix_multiply([[float("nan")]], [[1]])


def test_pareto_validates_single_candidate_values():
    with pytest.raises(ValueError):
        pareto_front({"only": {"score": float("inf")}}, maximize={"score": True})


def test_simulated_annealing_rejects_wrong_neighbor_dimension():
    with pytest.raises(ValueError):
        simulated_annealing(
            lambda x: sum(v * v for v in x),
            [0.0, 1.0],
            lambda x, rng: [0.0],
            iterations=1,
            seed=1,
        )


def test_gradient_descent_rejects_non_finite_tolerance():
    with pytest.raises(ValueError):
        gradient_descent(lambda x: x[0] ** 2, lambda x: [2 * x[0]], [1], tolerance=float("nan"))


def test_astar_rejects_negative_edge_even_outside_reachable_component():
    graph = {"s": [("g", 1)], "isolated": [("x", -2)]}
    with pytest.raises(ValueError):
        a_star(graph, "s", "g", lambda node, goal: 0)


def test_dijkstra_raises_on_path_cost_overflow():
    graph = {"s": [("a", 1.7e308)], "a": [("g", 1.7e308)]}
    with pytest.raises(ArithmeticError):
        dijkstra(graph, "s", "g")


def test_astar_raises_on_path_cost_overflow():
    graph = {"s": [("a", 1.7e308)], "a": [("g", 1.7e308)]}
    with pytest.raises(ArithmeticError):
        a_star(graph, "s", "g", lambda node, goal: 0)


def test_scaled_pivoting_handles_rows_with_different_scales():
    solution = solve_linear_system(
        [[1e20, 0], [0, 1e-20]],
        [3e20, 4e-20],
    )
    assert solution == pytest.approx([3, 4])


def test_minmax_normalize_handles_extreme_finite_values():
    result = minmax_normalize([-1e308, 0.0, 1e308])
    assert result == pytest.approx([0.0, 0.5, 1.0])


def test_softmax_handles_large_finite_scores():
    result = softmax([1e308, 1e308 - 1e292, 1e308], temperature=1.0)
    assert sum(result) == pytest.approx(1.0)
    assert result[0] == pytest.approx(result[2])


def test_matrix_multiply_raises_on_result_overflow():
    with pytest.raises(ArithmeticError):
        matrix_multiply([[1e308]], [[1e308]])


def test_bm25_validates_parameters_and_limit():
    with pytest.raises(ValueError):
        BM25Index([("a", "text")], k1=0)
    with pytest.raises(ValueError):
        BM25Index([("a", "text")], b=1.1)
    index = BM25Index([("a", "text")])
    with pytest.raises(ValueError):
        index.search("text", limit=-1)


def test_bm25_rejects_duplicate_document_ids():
    with pytest.raises(ValueError):
        BM25Index([("same", "first"), ("same", "second")])


def test_bm25_returns_only_matching_documents_and_empty_query_is_empty():
    index = BM25Index([("a", "alpha beta"), ("b", "gamma delta")])
    assert [doc_id for doc_id, _ in index.search("alpha")] == ["a"]
    assert index.search("") == []


def test_bm25_supports_custom_tokenizer():
    index = BM25Index(
        [("a", "北京大学"), ("b", "上海大学")],
        tokenizer=lambda text: [text[:2], text[2:]],
    )
    assert index.search("北京")[0][0] == "a"


def test_ranking_rejects_non_finite_values_and_duplicate_ids():
    with pytest.raises(ValueError):
        rank_candidates([Candidate("a", {"x": float("nan")})], {"x": 1})
    with pytest.raises(ValueError):
        rank_candidates([Candidate("a"), Candidate("a")], {})


def test_decision_confidence_is_zero_without_comparison():
    decision = decide([Candidate("only", {"x": -5})], {"x": 1})
    assert decision.selected_id == "only"
    assert decision.confidence == 0.0


def test_decision_confidence_is_only_a_rank_margin():
    decision = decide(
        [Candidate("best", {"x": 2}), Candidate("second", {"x": 1})],
        {"x": 1},
    )
    assert 0 < decision.confidence < 1
    assert "启发值" in decision.rationale


def test_preference_update_rejects_overflowing_margin():
    with pytest.raises(ArithmeticError):
        update_preference_weights(
            {"x": 1e308, "y": 1e308},
            {"x": 1e308, "y": 1e308},
            {"x": 0.0, "y": 0.0},
        )


def test_dijkstra_and_astar_match_floyd_warshall_on_seeded_graphs():
    rng = random.Random(20261218)
    for size in range(2, 8):
        for _ in range(5):
            graph = {node: [] for node in range(size)}
            distances = [[float("inf")] * size for _ in range(size)]
            for node in range(size):
                distances[node][node] = 0.0
            for source in range(size):
                for target in range(size):
                    if source != target and rng.random() < 0.3:
                        weight = float(rng.randint(0, 9))
                        graph[source].append((target, weight))
                        distances[source][target] = min(
                            distances[source][target], weight
                        )
            for middle in range(size):
                for source in range(size):
                    for target in range(size):
                        distances[source][target] = min(
                            distances[source][target],
                            distances[source][middle] + distances[middle][target],
                        )
            for source in range(size):
                for target in range(size):
                    expected = distances[source][target]
                    dijkstra_result = dijkstra(graph, source, target)
                    astar_result = a_star(graph, source, target, lambda _n, _g: 0)
                    if math.isinf(expected):
                        assert dijkstra_result is None
                        assert astar_result is None
                    else:
                        assert dijkstra_result is not None
                        assert astar_result is not None
                        assert dijkstra_result[0] == pytest.approx(expected)
                        assert astar_result[0] == pytest.approx(expected)
                        assert dijkstra_result[1][0] == source
                        assert dijkstra_result[1][-1] == target


def test_bm25_score_matches_reference_formula():
    index = BM25Index([
        ("a", "cat cat dog"),
        ("b", "cat fish"),
        ("c", "dog fish fish"),
    ])
    results = dict(index.search("cat"))
    idf = math.log1p((3 - 2 + 0.5) / (2 + 0.5))
    avgdl = 8 / 3
    score_a = idf * 2 * 2.5 / (2 + 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl))
    score_b = idf * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 2 / avgdl))
    assert results["a"] == pytest.approx(score_a)
    assert results["b"] == pytest.approx(score_b)


def test_depth_first_search_returns_valid_path():
    graph = {"s": ["a", "b"], "a": ["g"], "b": ["g"]}
    path = depth_first_search(graph, "s", "g")
    assert path[0] == "s"
    assert path[-1] == "g"
    assert all(right in graph.get(left, []) for left, right in zip(path, path[1:]))


def test_bellman_ford_handles_negative_edges():
    graph = {
        "s": [("a", 4), ("b", 5)],
        "b": [("a", -2)],
        "a": [("g", 2)],
    }
    assert bellman_ford(graph, "s", "g") == (5.0, ["s", "b", "a", "g"])


def test_bellman_ford_detects_reachable_negative_cycle():
    graph = {"s": [("a", 1)], "a": [("b", -2)], "b": [("a", 1)]}
    with pytest.raises(ValueError):
        bellman_ford(graph, "s", "a")


def test_bellman_ford_ignores_unreachable_negative_cycle():
    graph = {"s": [("g", 3)], "x": [("y", -2)], "y": [("x", 1)]}
    assert bellman_ford(graph, "s", "g") == (3.0, ["s", "g"])


def test_floyd_warshall_all_pairs_and_negative_edges():
    graph = {"s": [("a", 4), ("b", 5)], "b": [("a", -2)], "a": [("g", 2)]}
    distances = floyd_warshall(graph)
    assert distances["s"]["g"] == pytest.approx(5.0)
    assert distances["g"]["s"] == float("inf")


def test_floyd_warshall_detects_negative_cycle():
    graph = {"a": [("b", -2)], "b": [("a", 1)]}
    with pytest.raises(ValueError):
        floyd_warshall(graph)


def test_union_find_connectivity_and_component_sizes():
    sets = UnionFind(["a", "b", "c", "d"])
    assert sets.component_count == 4
    assert sets.union("a", "b") is True
    assert sets.union("b", "c") is True
    assert sets.union("a", "c") is False
    assert sets.connected("a", "c")
    assert sets.component_size("b") == 3
    assert sets.component_count == 2
    with pytest.raises(KeyError):
        sets.find("missing")
