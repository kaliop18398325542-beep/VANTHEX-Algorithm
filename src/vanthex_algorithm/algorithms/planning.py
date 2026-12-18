from collections import defaultdict, deque
from collections.abc import Sequence
from ..core.types import Task

def topological_plan(tasks: Sequence[Task]) -> list[str]:
    """Return a deterministic dependency-respecting task order.

    Raises ValueError for unknown dependencies or dependency cycles.
    """
    by_id = {task.id: task for task in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("任务 ID 必须唯一")
    indegree = {task.id: 0 for task in tasks}
    outgoing: dict[str, list[str]] = defaultdict(list)
    for task in tasks:
        for dep in task.dependencies:
            if dep not in by_id:
                raise ValueError(f"未知依赖: {dep}")
            outgoing[dep].append(task.id)
            indegree[task.id] += 1
    ready = deque(sorted(k for k, v in indegree.items() if v == 0))
    result = []
    while ready:
        node = ready.popleft()
        result.append(node)
        for nxt in sorted(outgoing[node]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    if len(result) != len(tasks):
        raise ValueError("检测到任务依赖环")
    return result
