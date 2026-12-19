import math
import pytest

from vanthex_algorithm.training.weights import (
    ParameterRegistry, he_normal, he_uniform, normal, ones, uniform,
    xavier_normal, xavier_uniform, zeros,
)


def test_initializers_are_seed_reproducible_and_shape_safe():
    assert normal((2, 3), seed=17).data == normal((2, 3), seed=17).data
    assert uniform((2, 3), seed=17).data == uniform((2, 3), seed=17).data
    assert zeros((2, 3)).data == (0.0,) * 6
    assert ones((2, 3)).data == (1.0,) * 6
    assert len(xavier_uniform((4, 6), seed=1).data) == 24
    assert len(xavier_normal((4, 6), seed=1).data) == 24
    assert len(he_uniform((4, 6), seed=1).data) == 24
    assert len(he_normal((4, 6), seed=1).data) == 24


def test_initializer_rejects_invalid_shapes_and_non_finite_values():
    with pytest.raises(ValueError):
        xavier_uniform((3,))
    with pytest.raises(ValueError):
        he_normal((0, 3))
    with pytest.raises(ValueError):
        uniform((2,), low=math.nan, high=1)


def test_parameter_registry_freeze_and_strict_roundtrip():
    registry = ParameterRegistry()
    weight = registry.register("weight", xavier_uniform((2, 2), seed=5))
    registry.register("bias", zeros((2,)))
    registry.freeze("bias")
    assert tuple(name for name, _ in registry.named_parameters(trainable_only=True)) == ("weight",)
    snapshot = registry.state_dict()
    weight.data = (9.0, 9.0, 9.0, 9.0)
    registry.load_state_dict(snapshot)
    assert weight.data == tuple(snapshot["weight"]["data"])
    assert weight.grad is None
    with pytest.raises(ValueError):
        registry.load_state_dict({"wrong": snapshot["weight"]})


def test_registry_rejects_shape_mismatch_without_partial_update():
    registry = ParameterRegistry()
    weight = registry.register("weight", zeros((2,)))
    before = weight.data
    with pytest.raises(ValueError):
        registry.load_state_dict({"weight": {"shape": [3], "data": [1, 2, 3]}})
    assert weight.data == before
