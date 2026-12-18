from vanthex_algorithm.training import (
    Adam, Embedding, LayerNorm, Linear, MultimodalTransformerFusion,
    SelfAttention, Tensor, TransformerBlock, load_multimodal_foundation,
)


def _linear(width_in, width_out, seed):
    values = [((i + seed) % 13 - 6) * 0.01 for i in range(width_in * width_out)]
    return Linear(Tensor(tuple(values), (width_in, width_out), True),
                  Tensor((0.0,) * width_out, (width_out,), True))


def _block(width=16, hidden=24):
    norm = lambda: LayerNorm(Tensor((1.0,) * width, (width,), True),
                             Tensor((0.0,) * width, (width,), True))
    attention = SelfAttention(_linear(width, width, 1), _linear(width, width, 2),
                              _linear(width, width, 3), _linear(width, width, 4))
    return TransformerBlock(norm(), attention, norm(),
                            _linear(width, hidden, 5), _linear(hidden, width, 6))


def test_multimodal_transformer_fuses_four_modalities_and_backpropagates():
    adapters, _, _ = load_multimodal_foundation()
    model = MultimodalTransformerFusion(adapters, (_block(),), _linear(16, 8, 7))
    inputs = {name: Tensor.from_data([[0.1 + index * 0.01] * 16])
              for index, name in enumerate(("vision", "audio", "spatial", "video"))}
    output = model(inputs)
    assert output.shape == (1, 8)
    loss = output.mean()
    loss.backward()
    assert all(parameter.grad is not None for parameter in model.parameters)
    assert all(value == value for value in output.data)


def test_multimodal_transformer_requires_single_sample_per_modality():
    adapters, _, _ = load_multimodal_foundation()
    model = MultimodalTransformerFusion(adapters, (_block(),), _linear(16, 8, 7))
    inputs = {name: Tensor.from_data([[0.1] * 16, [0.2] * 16])
              for name in ("vision", "audio", "spatial", "video")}
    try:
        model(inputs)
    except ValueError as error:
        assert "shape [1, 16]" in str(error)
    else:
        raise AssertionError("batched sequence input must be rejected explicitly")
