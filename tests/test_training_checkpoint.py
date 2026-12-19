import json
import pytest

from vanthex_algorithm.training.checkpoint import load_weights, save_weights
from vanthex_algorithm.training.weights import ParameterRegistry, xavier_uniform, zeros


def test_weight_checkpoint_roundtrip_and_metadata(tmp_path):
    registry = ParameterRegistry()
    weight = registry.register("encoder.weight", xavier_uniform((2, 3), seed=42))
    registry.register("encoder.bias", zeros((3,)))
    path = tmp_path / "model.vhxweights.json"
    expected = weight.data
    save_weights(path, registry, metadata={"epoch": 3, "model": "test"})
    weight.data = (8.0,) * 6
    metadata = load_weights(path, registry)
    assert weight.data == expected
    assert metadata == {"epoch": 3, "model": "test"}


def test_checkpoint_rejects_unknown_format_without_mutating_parameters(tmp_path):
    registry = ParameterRegistry()
    weight = registry.register("weight", zeros((2,)))
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"format": "unknown", "parameters": {}}))
    with pytest.raises(ValueError):
        load_weights(path, registry)
    assert weight.data == (0.0, 0.0)
