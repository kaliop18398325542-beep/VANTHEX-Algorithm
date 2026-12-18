from dataclasses import dataclass

import pytest

from vanthex_algorithm.ai_core import (
    AlgorithmInput,
    AlgorithmOutput,
    AlgorithmRegistry,
    AlgorithmSpec,
    DuplicateAlgorithmError,
    UnknownAlgorithmError,
)


@dataclass
class EchoAlgorithm:
    spec: AlgorithmSpec

    def run(self, request: AlgorithmInput) -> AlgorithmOutput:
        return AlgorithmOutput(
            payload=request.payload,
            algorithm_id=self.spec.algorithm_id,
            diagnostics={"task_id": request.task_id},
        )


def test_algorithm_contract_and_registry_lookup():
    algorithm = EchoAlgorithm(
        AlgorithmSpec(
            algorithm_id="memory.echo",
            name="Echo",
            version="0.1.0",
            domain="memory",
            capabilities=("memory.read", "memory.write"),
        )
    )
    registry = AlgorithmRegistry()
    registry.register(algorithm)

    result = registry.get("memory.echo").run(
        AlgorithmInput(payload={"text": "hello"}, task_id="task-1")
    )

    assert result.payload == {"text": "hello"}
    assert result.algorithm_id == "memory.echo"
    assert result.diagnostics["task_id"] == "task-1"
    assert len(registry) == 1


def test_registry_capability_lookup_is_stable():
    registry = AlgorithmRegistry()
    for algorithm_id in ("vision.detect", "audio.vad"):
        registry.register(
            EchoAlgorithm(
                AlgorithmSpec(
                    algorithm_id=algorithm_id,
                    name=algorithm_id,
                    version="0.1.0",
                    domain=algorithm_id.split(".")[0],
                    capabilities=("perception.detect",),
                )
            )
        )

    assert [item.spec.algorithm_id for item in registry.find_by_capability(
        "perception.detect"
    )] == ["audio.vad", "vision.detect"]


def test_registry_rejects_duplicate_ids_and_unknown_ids():
    algorithm = EchoAlgorithm(
        AlgorithmSpec("reasoning.test", "Test", "0.1.0", "reasoning")
    )
    registry = AlgorithmRegistry()
    registry.register(algorithm)

    with pytest.raises(DuplicateAlgorithmError):
        registry.register(algorithm)
    with pytest.raises(UnknownAlgorithmError):
        registry.get("missing")


def test_contracts_validate_required_fields():
    with pytest.raises(ValueError):
        AlgorithmInput(payload=None, task_id=" ")
    with pytest.raises(ValueError):
        AlgorithmSpec("", "name", "0.1.0", "training")
    with pytest.raises(ValueError):
        AlgorithmSpec(
            "x", "name", "0.1.0", "training", capabilities=("train", "train")
        )
