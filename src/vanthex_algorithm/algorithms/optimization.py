import math
import random
from collections.abc import Callable, Mapping


def gradient_descent(
    objective: Callable[[list[float]], float],
    gradient: Callable[[list[float]], list[float]],
    initial: list[float],
    *,
    learning_rate: float = 0.01,
    iterations: int = 1000,
    tolerance: float = 1e-8,
) -> tuple[list[float], float, int]:
    """Minimize a differentiable objective using fixed-step gradient descent."""
    if learning_rate <= 0 or not math.isfinite(learning_rate):
        raise ValueError("learning_rate 必须为有限正数")
    if not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations 必须为非负整数")
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance 必须为有限非负数")
    x = [float(value) for value in initial]
    if not all(math.isfinite(value) for value in x):
        raise ValueError("初始点必须为有限数")
    for step in range(iterations):
        value = float(objective(x))
        grad = [float(component) for component in gradient(x)]
        if len(grad) != len(x) or not math.isfinite(value) or not all(
            math.isfinite(component) for component in grad
        ):
            raise ValueError("目标函数或梯度返回了无效值")
        norm = math.sqrt(sum(component * component for component in grad))
        if norm <= tolerance:
            return x, value, step
        x = [value - learning_rate * component for value, component in zip(x, grad)]
        if not all(math.isfinite(value) for value in x):
            raise ArithmeticError("梯度下降产生非有限参数")
    final_value = float(objective(x))
    if not math.isfinite(final_value):
        raise ArithmeticError("目标函数产生非有限结果")
    return x, final_value, iterations


def simulated_annealing(
    objective: Callable[[list[float]], float],
    initial: list[float],
    neighbor: Callable[[list[float], random.Random], list[float]],
    *,
    initial_temperature: float = 1.0,
    cooling: float = 0.995,
    iterations: int = 1000,
    seed: int | None = None,
) -> tuple[list[float], float]:
    """Minimize an objective with a reproducible geometric cooling schedule."""
    if initial_temperature <= 0 or not math.isfinite(initial_temperature):
        raise ValueError("initial_temperature 必须为有限正数")
    if not 0 < cooling < 1 or not math.isfinite(cooling):
        raise ValueError("cooling 必须位于 (0, 1)")
    if not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations 必须为非负整数")
    rng = random.Random(seed)
    current = [float(value) for value in initial]
    if not all(math.isfinite(value) for value in current):
        raise ValueError("初始点必须为有限数")
    current_score = float(objective(current))
    if not math.isfinite(current_score):
        raise ValueError("目标函数返回了非有限值")
    best, best_score = current[:], current_score
    temperature = initial_temperature
    for _ in range(iterations):
        candidate = [float(value) for value in neighbor(current[:], rng)]
        if len(candidate) != len(current) or not all(
            math.isfinite(value) for value in candidate
        ):
            raise ValueError("邻域函数必须返回同维度的有限向量")
        score = float(objective(candidate))
        if not math.isfinite(score):
            raise ValueError("目标函数返回了非有限值")
        delta = score - current_score
        if delta <= 0 or (temperature > 0 and rng.random() < math.exp(-delta / temperature)):
            current, current_score = candidate, score
        if current_score < best_score:
            best, best_score = current[:], current_score
        temperature *= cooling
    return best, best_score


def pareto_front(
    candidates: Mapping[str, Mapping[str, float]],
    *,
    maximize: Mapping[str, bool],
) -> list[str]:
    """Return non-dominated candidate IDs in deterministic input order."""
    objectives = list(maximize)
    if not objectives:
        raise ValueError("至少需要一个优化目标")
    ids = list(candidates)
    for cid, values in candidates.items():
        missing = [key for key in objectives if key not in values]
        if missing:
            raise ValueError(f"候选项 {cid} 缺少目标: {missing}")
        for key in objectives:
            if not math.isfinite(float(values[key])):
                raise ValueError("目标值必须为有限数")

    def dominates(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
        no_worse, strictly_better = True, False
        for key in objectives:
            av, bv = float(a[key]), float(b[key])
            if maximize[key]:
                no_worse = no_worse and av >= bv
                strictly_better = strictly_better or av > bv
            else:
                no_worse = no_worse and av <= bv
                strictly_better = strictly_better or av < bv
        return no_worse and strictly_better

    return [
        cid for cid in ids
        if not any(
            other != cid and dominates(candidates[other], candidates[cid])
            for other in ids
        )
    ]
