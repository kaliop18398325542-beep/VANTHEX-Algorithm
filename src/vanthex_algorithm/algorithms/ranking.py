from collections.abc import Mapping, Sequence
from ..core.types import Candidate, Decision

def rank_candidates(candidates: Sequence[Candidate], weights: Mapping[str, float], *, min_score: float = float("-inf")) -> list[tuple[Candidate, float]]:
    """Weighted linear ranking; missing features contribute zero."""
    ranked = [(candidate, sum(float(candidate.features.get(k, 0.0)) * float(w) for k, w in weights.items())) for candidate in candidates]
    return sorted((x for x in ranked if x[1] >= min_score), key=lambda item: (-item[1], item[0].id))

def decide(candidates: Sequence[Candidate], weights: Mapping[str, float]) -> Decision:
    ranked = rank_candidates(candidates, weights)
    if not ranked:
        return Decision(None, 0.0, 0.0, "没有可用候选项")
    best, score = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = max(0.0, score - second)
    confidence = margin / (abs(score) + abs(second) + 1e-9)
    confidence = min(1.0, max(0.0, confidence))
    return Decision(best.id, score, confidence, "按加权特征评分排序", tuple((c.id, s) for c, s in ranked[1:]))
