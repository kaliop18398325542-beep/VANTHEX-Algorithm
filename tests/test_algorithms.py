import pytest
from vanthex_algorithm import Candidate, Task, rank_candidates, topological_plan, BM25Index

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
