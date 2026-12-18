import pytest

from vanthex_algorithm.training import Adam, SGD, Tensor
from vanthex_algorithm.training.training_state import (
    load_training_state, optimizer_state_dict, save_training_state,
)
from vanthex_algorithm.training.weights import ParameterRegistry


def _registry():
    registry = ParameterRegistry()
    registry.register("weight", Tensor.from_data([[1.0, 2.0]], requires_grad=True))
    return registry


@pytest.mark.parametrize("optimizer", [Adam(learning_rate=0.01), SGD(learning_rate=0.1, momentum=0.8)])
def test_training_state_roundtrip_restores_optimizer_and_weights(tmp_path, optimizer):
    registry = _registry()
    optimizer.step((1.0, 2.0), (0.5, -0.25))
    expected_optimizer = optimizer_state_dict(optimizer)
    expected_weights = registry.state_dict()
    path = tmp_path / "resume.vhxstate.json"
    save_training_state(path, registry, optimizer, epoch=4, global_step=19,
                        metadata={"run": "unit-test"})

    restored_registry = _registry()
    restored_optimizer = (Adam(learning_rate=0.01) if isinstance(optimizer, Adam)
                          else SGD(learning_rate=0.1, momentum=0.8))
    result = load_training_state(path, restored_registry, restored_optimizer)
    assert result == {"epoch": 4, "global_step": 19, "metadata": {"run": "unit-test"}}
    assert restored_registry.state_dict() == expected_weights
    assert optimizer_state_dict(restored_optimizer) == expected_optimizer


def test_training_state_rejects_optimizer_config_mismatch_without_weight_mutation(tmp_path):
    registry = _registry()
    path = tmp_path / "state.json"
    save_training_state(path, registry, Adam(learning_rate=0.01),
                        epoch=0, global_step=0)
    restored = _registry()
    parameter = restored.parameters()[0]
    parameter.data = (8.0, 9.0)
    with pytest.raises(ValueError):
        load_training_state(path, restored, Adam(learning_rate=0.02))
    assert parameter.data == (8.0, 9.0)



def test_training_state_rejects_optimizer_vector_size_mismatch_without_mutation(tmp_path):
    import json

    registry = _registry()
    optimizer = Adam(learning_rate=0.01)
    optimizer.step((1.0, 2.0), (0.5, -0.25))
    path = tmp_path / "state.json"
    save_training_state(path, registry, optimizer, epoch=1, global_step=1)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["optimizer"]["first"] = [0.1]
    payload["optimizer"]["second"] = [0.2]
    path.write_text(json.dumps(payload), encoding="utf-8")

    restored = _registry()
    parameter = restored.parameters()[0]
    parameter.data = (8.0, 9.0)
    with pytest.raises(ValueError, match="moment vector size"):
        load_training_state(path, restored, Adam(learning_rate=0.01))
    assert parameter.data == (8.0, 9.0)
