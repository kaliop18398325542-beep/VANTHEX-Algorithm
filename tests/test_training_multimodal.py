from vanthex_algorithm.training import Tensor, load_multimodal_foundation


def test_multimodal_foundation_loads_and_runs_forward():
    model, registry, metadata = load_multimodal_foundation()
    assert metadata["kind"] == "seeded_initialization_not_pretrained"
    assert len(registry.parameters()) == 12
    inputs = {name: Tensor.from_data([[0.1] * 16, [0.2] * 16])
              for name in ("vision", "audio", "spatial", "video")}
    output = model(inputs)
    assert output.shape == (2, 16)
    assert all(value == value for value in output.data)


def test_concat_columns_backpropagates_to_all_inputs():
    left = Tensor.from_data([[1.0, 2.0]], requires_grad=True)
    right = Tensor.from_data([[3.0]], requires_grad=True)
    joined = Tensor.concat_columns((left, right))
    joined.sum().backward()
    assert left.grad == (1.0, 1.0)
    assert right.grad == (1.0,)
