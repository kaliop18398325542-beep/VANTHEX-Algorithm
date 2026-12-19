from vanthex_algorithm.core.pipelines import build_graph_engine


def test_graph_pipeline_executes_selected_bfs_and_dijkstra():
    engine = build_graph_engine()
    graph = {
        "a": [("b", 2), ("c", 5)],
        "b": [("c", 1)],
        "c": [],
    }
    report = engine.run(
        {"graph": graph, "start": "a", "goal": "c"},
        algorithms=("graph.bfs", "graph.dijkstra"),
    )
    assert report.succeeded
    assert report.outputs["graph.bfs.result"] == ["a", "c"]
    assert report.outputs["graph.dijkstra.result"] == (3.0, ["a", "b", "c"])
    assert [item.name for item in report.executions] == [
        "graph.bfs",
        "graph.dijkstra",
    ]


def test_graph_pipeline_supports_astar_and_bellman_ford():
    engine = build_graph_engine()
    graph = {"s": [("a", 2), ("t", 8)], "a": [("t", 2)], "t": []}
    report = engine.run(
        {
            "graph": graph,
            "start": "s",
            "goal": "t",
            "heuristic": lambda node, goal: 0,
        },
        algorithms=("graph.a_star", "graph.bellman_ford"),
    )
    assert report.succeeded
    assert report.outputs["graph.a_star.result"] == (4.0, ["s", "a", "t"])
    assert report.outputs["graph.bellman_ford.result"] == (4.0, ["s", "a", "t"])


def test_graph_pipeline_exposes_all_pairs_distances():
    engine = build_graph_engine()
    report = engine.run(
        {"graph": {"a": [("b", 3)], "b": []}},
        algorithms=("graph.floyd_warshall",),
    )
    assert report.succeeded
    assert report.outputs["graph.floyd_warshall.result"]["a"]["b"] == 3.0


def test_graph_pipeline_validates_selected_operation_inputs():
    engine = build_graph_engine()
    report = engine.run({}, algorithms=("graph.a_star",))
    assert report.executions[0].status == "failed"
    assert "heuristic" in report.executions[0].error
