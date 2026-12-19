import math
from collections.abc import Mapping, Sequence

from ..core.types import Candidate, Decision


def rank_candidates(
    candidates: Sequence[Candidate],
    weights: Mapping[str, float],
    *,
    min_score: float = float("-inf"),
) -> list[tuple[Candidate, float]]:
    """Rank candidates by a finite weighted linear score.

    Missing features contribute zero. Candidate IDs must be unique.
    """
    if math.isnan(min_score):
        raise ValueError("min_score 不能是 NaN")
    ids = [candidate.id for candidate in candidates]
    if any(not isinstance(candidate_id, str) for candidate_id in ids):
        raise ValueError("候选项 ID 必须为字符串")
    if len(set(ids)) != len(ids):
        raise ValueError("候选项 ID 必须唯一")
    numeric_weights: dict[str, float] = {}
    for key, weight in weights.items():
        try:
            value = float(weight)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("权重必须为数值") from exc
        if not math.isfinite(value):
            raise ValueError("权重必须为有限数")
        numeric_weights[key] = value

    ranked: list[tuple[Candidate, float]] = []
    for candidate in candidates:
        score = 0.0
        for key, weight in numeric_weights.items():
            try:
                feature = float(candidate.features.get(key, 0.0))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("候选特征必须为数值") from exc
            if not math.isfinite(feature):
                raise ValueError("候选特征必须为有限数")
            score += feature * weight
            if not math.isfinite(score):
                raise ArithmeticError("加权评分溢出为非有限数")
        if score >= min_score:
            ranked.append((candidate, score))
    return sorted(ranked, key=lambda item: (-item[1], item[0].id))


def decide(candidates: Sequence[Candidate], weights: Mapping[str, float]) -> Decision:
    """Select the top candidate; confidence is a ranking-margin heuristic.

    The confidence field is not a calibrated probability. With fewer than two
    ranked candidates, there is no comparison margin and confidence is zero.
    """
    ranked = rank_candidates(candidates, weights)
    if not ranked:
        return Decision(None, 0.0, 0.0, "没有可用候选项")
    best, score = ranked[0]
    if len(ranked) < 2:
        confidence = 0.0
    else:
        second = ranked[1][1]
        margin = max(0.0, score - second)
        confidence = margin / (abs(score) + abs(second) + 1e-9)
        confidence = min(1.0, max(0.0, confidence))
    return Decision(
        best.id,
        score,
        confidence,
        "按加权特征评分排序；置信度为排序间隔启发值",
        tuple((candidate.id, value) for candidate, value in ranked[1:]),
    )
