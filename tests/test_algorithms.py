import pytest
from vanthex_algorithm import (
    Candidate, Task, rank_candidates, topological_plan, BM25Index,
    minmax_normalize, softmax, pareto_front, update_preference_weights,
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
    assert minmax_normalize([2, 4, 6]) == [0.0, 0.5, 1.0]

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
              "c": {"quality": 3, "cost": 8}}
    assert pareto_front(points, maximize={"quality": True, "cost": False}) == ["b", "c"]

def test_pairwise_feedback_update():
    updated = update_preference_weights(
        {"speed": 0.0, "quality": 0.0},
        {"speed": 0.2, "quality": 0.9},
        {"speed": 0.8, "quality": 0.1},
        learning_rate=0.2,
    )
    assert updated["quality"] > updated["speed"]
