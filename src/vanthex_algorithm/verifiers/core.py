"""Dependency-free reward verifier primitives."""
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Protocol

@dataclass(frozen=True)
class VerificationResult:
    reward: float
    correct: bool
    reason: str
    verifier: str
    def __post_init__(self) -> None:
        if self.reward < 0.0 or self.reward > 1.0:
            raise ValueError("reward must be within [0, 1]")

class Verifier(Protocol):
    def verify(self, candidate: str, reference: str) -> VerificationResult: ...

class ExactMatchVerifier:
    """Whitespace-trimmed lexical comparison, not semantic equivalence."""
    def verify(self, candidate: str, reference: str) -> VerificationResult:
        if not isinstance(candidate, str) or not isinstance(reference, str):
            raise TypeError("candidate and reference must be strings")
        if not candidate.strip():
            return VerificationResult(0.0, False, "empty_candidate", "exact_match")
        ok = candidate.strip() == reference.strip()
        return VerificationResult(float(ok), ok, "exact_match" if ok else "mismatch", "exact_match")

class NumericVerifier:
    """Compare finite decimal values with an explicit absolute tolerance."""
    def __init__(self, *, absolute_tolerance: str | float = "0") -> None:
        try:
            tolerance = Decimal(str(absolute_tolerance))
        except InvalidOperation as exc:
            raise ValueError("absolute_tolerance must be finite and non-negative") from exc
        if not tolerance.is_finite() or tolerance < 0:
            raise ValueError("absolute_tolerance must be finite and non-negative")
        self.absolute_tolerance = tolerance

    def verify(self, candidate: str, reference: str) -> VerificationResult:
        if not isinstance(candidate, str) or not isinstance(reference, str):
            raise TypeError("candidate and reference must be strings")
        try:
            actual, expected = Decimal(candidate.strip()), Decimal(reference.strip())
        except (InvalidOperation, ValueError):
            return VerificationResult(0.0, False, "invalid_number", "numeric")
        if not actual.is_finite() or not expected.is_finite():
            return VerificationResult(0.0, False, "non_finite_number", "numeric")
        ok = abs(actual - expected) <= self.absolute_tolerance
        return VerificationResult(float(ok), ok, "within_tolerance" if ok else "outside_tolerance", "numeric")
