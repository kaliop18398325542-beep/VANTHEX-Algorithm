"""Model-agnostic contracts for the VANTHEX AI algorithm core."""

from .contracts import Algorithm, AlgorithmInput, AlgorithmOutput, AlgorithmSpec
from .registry import AlgorithmRegistry, DuplicateAlgorithmError, UnknownAlgorithmError

__all__ = [
    "Algorithm",
    "AlgorithmInput",
    "AlgorithmOutput",
    "AlgorithmSpec",
    "AlgorithmRegistry",
    "DuplicateAlgorithmError",
    "UnknownAlgorithmError",
]
