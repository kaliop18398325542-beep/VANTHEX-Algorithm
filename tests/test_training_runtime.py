import asyncio

import pytest

from vanthex_algorithm.training.checkpoint import save_weights
from vanthex_algorithm.training.factory import create_sequence_foundation
from vanthex_algorithm.training.runtime import (
    RuntimeConfig, RuntimeState, VANTHEXRuntime,
)
from vanthex_algorithm.training.sequence import sequence_parameter_registry
from vanthex_algorithm.training.tokenizer import ByteTokenizer


def _trained_weights(path, *, context=8, width=8):
    tokenizer = ByteTokenizer()
    model = create_sequence_foundation(
        vocabulary_size=tokenizer.VOCAB_SIZE,
        model_width=width,
        max_sequence_length=context,
        num_layers=1,
        feedforward_width=16,
        seed=11,
        causal=True,
        num_heads=1,
    )
    save_weights(
        path,
        sequence_parameter_registry(model),
        metadata={
            "model_type": "vanthex-causal-sequence",
            "weights_status": "trained_from_supplied_corpus",
        },
    )


def _config(*, context=8, width=8, **kwargs):
    return RuntimeConfig(
        model_width=width,
        max_sequence_length=context,
        num_layers=1,
        feedforward_width=16,
        num_heads=1,
        max_new_tokens=3,
        **kwargs,
    )


def test_runtime_requires_explicit_permission_for_random_initialization():
    runtime = VANTHEXRuntime(config=_config())
    with pytest.raises(ValueError, match="no trained weights"):
        runtime.start()
    assert runtime.state is RuntimeState.FAILED


def test_runtime_loads_weights_warms_up_generates_and_closes(tmp_path):
    weights = tmp_path / "trained.json"
    _trained_weights(weights)
    runtime = VANTHEXRuntime(config=_config(), weights_path=weights)

    ready = runtime.start()
    assert ready.state == "ready"
    assert ready.weights_status == "trained_from_supplied_corpus"
    assert runtime.generate("A", max_new_tokens=2)["generated_tokens"] <= 2

    snapshot = runtime.snapshot()
    assert snapshot.requests_total == 1
    assert snapshot.active_requests == 0
    assert snapshot.tokens_generated <= 2
    runtime.close()
    assert runtime.state is RuntimeState.STOPPED
    with pytest.raises(RuntimeError, match="not ready"):
        runtime.generate("A")


def test_runtime_supports_explicit_untrained_smoke_test_mode():
    runtime = VANTHEXRuntime(config=_config(allow_untrained=True))
    snapshot = runtime.start()
    assert snapshot.state == "ready"
    assert snapshot.weights_status == "random_initialization_not_trained"
    runtime.close()


def test_runtime_rejects_weight_architecture_mismatch(tmp_path):
    weights = tmp_path / "wrong-shape.json"
    _trained_weights(weights, context=8, width=8)
    runtime = VANTHEXRuntime(
        config=_config(context=8, width=16),
        weights_path=weights,
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        runtime.start()
    assert runtime.state is RuntimeState.FAILED


def test_async_runtime_api_uses_same_request_path(tmp_path):
    weights = tmp_path / "trained.json"
    _trained_weights(weights)
    runtime = VANTHEXRuntime(config=_config(), weights_path=weights)
    runtime.start()
    result = asyncio.run(runtime.agenerate("B", max_new_tokens=1))
    assert result["prompt_tokens"] == 2
    assert result["generated_tokens"] <= 1
    assert runtime.snapshot().requests_total == 1
    runtime.close()


def test_runtime_config_rejects_invalid_capacity():
    with pytest.raises(ValueError, match="max_concurrent_requests"):
        RuntimeConfig(max_concurrent_requests=0)
    with pytest.raises(ValueError, match="divisible"):
        RuntimeConfig(model_width=10, num_heads=4)
