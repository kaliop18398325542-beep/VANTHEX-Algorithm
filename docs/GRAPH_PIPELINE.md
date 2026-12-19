# Graph pipeline adapter

The unified `VANTHEXEngine` can execute graph algorithms through the
`build_graph_engine()` factory in `vanthex_algorithm.core`.

The factory registers the repository's existing implementations; it does not
replace them or silently select one algorithm for another. Select the operation
explicitly when calling `run`.

| Operation | Required input keys | Output key |
|---|---|---|
| `graph.bfs` | `graph`, `start`, `goal` | `graph.bfs.result` |
| `graph.dfs` | `graph`, `start`, `goal` | `graph.dfs.result` |
| `graph.dijkstra` | `graph`, `start`, `goal` | `graph.dijkstra.result` |
| `graph.a_star` | `graph`, `start`, `goal`, `heuristic` | `graph.a_star.result` |
| `graph.bellman_ford` | `graph`, `start`, `goal` | `graph.bellman_ford.result` |
| `graph.floyd_warshall` | `graph` | `graph.floyd_warshall.result` |

Example:

```python
from vanthex_algorithm.core import build_graph_engine

engine = build_graph_engine()
report = engine.run(
    {
        "graph": {"A": [("B", 2)], "B": []},
        "start": "A",
        "goal": "B",
    },
    algorithms=("graph.dijkstra",),
)
assert report.succeeded
assert report.outputs["graph.dijkstra.result"] == (2.0, ["A", "B"])
```

A* callers must supply a heuristic callable. Optimality requires that heuristic
to be admissible. Dijkstra and A* require finite non-negative edge weights;
Bellman-Ford supports negative edges but rejects reachable negative cycles.
BFS minimizes edge count, not weighted cost. DFS returns a discovered path and
does not promise shortest-path optimality.

This is the first executable domain adapter set, not a claim that every VANTHEX
algorithm family has been registered or that the complete multimodal runtime
has passed end-to-end validation.
