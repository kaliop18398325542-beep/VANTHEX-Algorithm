from dataclasses import dataclass, field
from typing import Any

@dataclass(frozen=True)
class Candidate:
    id: str
    features: dict[str, float] = field(default_factory=dict)
    payload: Any = None

@dataclass(frozen=True)
class Decision:
    selected_id: str | None
    score: float
    confidence: float
    rationale: str
    alternatives: tuple[tuple[str, float], ...] = ()

@dataclass(frozen=True)
class Task:
    id: str
    dependencies: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
