from vanthex_algorithm.training.starter import load_starter_model, relu_model
from vanthex_algorithm.training import Tensor


def test_committed_starter_weights_load_and_forward():
    encoder, head, registry, metadata = load_starter_model()
    assert metadata["kind"] == "seeded_initialization_not_pretrained"
    assert len(registry.parameters()) == 4
    output = relu_model(encoder, head, Tensor.from_data([[0.1] * 16]))
    assert output.shape == (1, 8)
    assert all(value == value for value in output.data)
