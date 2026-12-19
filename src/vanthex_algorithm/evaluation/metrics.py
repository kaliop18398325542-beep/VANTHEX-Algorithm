def precision_at_k(relevant: set[str], ranked_ids: list[str], k: int) -> float:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k 必须大于 0")
    selected = ranked_ids[:k]
    return len(relevant.intersection(selected)) / k

def recall_at_k(relevant: set[str], ranked_ids: list[str], k: int) -> float:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k 必须大于 0")
    if not relevant:
        return 0.0
    selected = ranked_ids[:k]
    return len(relevant.intersection(selected)) / len(relevant)
