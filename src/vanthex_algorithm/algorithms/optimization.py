from collections.abc import Mapping

def pareto_front(
    candidates: Mapping[str, Mapping[str, float]],
    *,
    maximize: Mapping[str, bool],
) -> list[str]:
    """Return non-dominated candidate IDs in deterministic input order.

    Every candidate must provide every objective. True means maximize;
    False means minimize. Equal points do not dominate each other.
    """
    objectives = list(maximize)
    if not objectives:
        raise ValueError("至少需要一个优化目标")
    ids = list(candidates)
    for cid, values in candidates.items():
        missing = [key for key in objectives if key not in values]
        if missing:
            raise ValueError(f"候选项 {cid} 缺少目标: {missing}")
    def dominates(a, b):
        no_worse = True
        strictly_better = False
        for key in objectives:
            av, bv = float(a[key]), float(b[key])
            if maximize[key]:
                no_worse &= av >= bv
                strictly_better |= av > bv
            else:
                no_worse &= av <= bv
                strictly_better |= av < bv
        return no_worse and strictly_better
    result = []
    for cid in ids:
        if not any(
            other != cid and dominates(candidates[other], candidates[cid])
            for other in ids
        ):
            result.append(cid)
    return result
