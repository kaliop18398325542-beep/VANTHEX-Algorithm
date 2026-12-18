def precision_at_k(relevant: set[str], ranked_ids: list[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k 必须大于 0")
    selected = ranked_ids[:k]
    return sum(item in relevant for item in selected) / k

def recall_at_k(relevant: set[str], ranked_ids: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    selected = ranked_ids[:k]
    return sum(item in relevant for item in selected) / len(relevant)
