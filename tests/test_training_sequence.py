import pytest

from vanthex_algorithm.training import (
    Adam, Embedding, LayerNorm, Linear, SequenceFoundation, SelfAttention,
    Tensor, TokenEmbedding, TransformerBlock, evaluate, token_cross_entropy,
    train_epoch,
)


def _linear(width_in, width_out, seed):
    values = [((i + seed) % 9 - 4) * 0.02 for i in range(width_in * width_out)]
    return Linear(Tensor(tuple(values), (width_in, width_out), True),
                  Tensor((0.0,) * width_out, (width_out,), True))


def _model():
    width, hidden, vocab = 4, 6, 7
    norm = lambda: LayerNorm(Tensor((1.0,) * width, (width,), True),
                             Tensor((0.0,) * width, (width,), True))
    attention = SelfAttention(_linear(width, width, 1), _linear(width, width, 2),
                              _linear(width, width, 3), _linear(width, width, 4))
    block = TransformerBlock(norm(), attention, norm(),
                             _linear(width, hidden, 5), _linear(hidden, width, 6))
    embedding = TokenEmbedding(
        Embedding(Tensor.from_data([[0.01 * (i + j + 1) for j in range(width)]
                                    for i in range(vocab)], requires_grad=True)),
        Embedding(Tensor.from_data([[0.02 * (i + j + 1) for j in range(width)]
                                    for i in range(5)], requires_grad=True)),
    )
    return SequenceFoundation(embedding, (block,), _linear(width, vocab, 8).weight,
                              Tensor((0.0,) * vocab, (vocab,), True))


def test_token_cross_entropy_matches_expected_and_backpropagates():
    logits = Tensor.from_data([[2.0, 0.0], [0.0, 2.0]], requires_grad=True)
    loss = token_cross_entropy(logits, (0, 1))
    assert loss.data[0] == pytest.approx(0.126928011)
    loss.backward()
    assert logits.grad == pytest.approx((-0.05960146, 0.05960146,
                                         0.05960146, -0.05960146))


def test_sequence_foundation_trains_and_evaluates():
    model = _model()
    samples = [((1, 2, 3), (1, 2, 3)), ((2, 3), (3, 2))]
    before = tuple(parameter.data for parameter in model.parameters)
    assert evaluate(model, samples)["loss"] > 0
    result = train_epoch(model, samples, Adam(learning_rate=0.005))
    assert result["samples"] == 2
    assert result["loss"] > 0
    assert any(parameter.data != old for parameter, old in zip(model.parameters, before))
    assert all(parameter.grad is None for parameter in model.parameters)


def test_token_cross_entropy_rejects_non_integer_targets():
    with pytest.raises(ValueError):
        token_cross_entropy(Tensor.from_data([[0.0, 1.0]]), (1.5,))


def test_multi_head_sequence_model_registry_and_training_step():
    from vanthex_algorithm.training import (
        MultiHeadSelfAttention, create_sequence_foundation, sequence_parameter_registry,
    )

    model = create_sequence_foundation(
        vocabulary_size=9, model_width=4, max_sequence_length=5,
        num_layers=1, feedforward_width=8, seed=31, num_heads=2, causal=True,
    )
    assert isinstance(model.blocks[0].attention, MultiHeadSelfAttention)
    registry = sequence_parameter_registry(model)
    assert any(name.startswith("blocks.0.attention.heads.1.") for name, _ in registry.named_parameters())
    samples = [((1, 2, 3), (2, 3, 4)), ((2, 3, 4), (3, 4, 5))]
    result = train_epoch(model, samples, Adam(learning_rate=0.001))
    assert result["samples"] == 2
    assert all(parameter.grad is None for parameter in model.parameters)



def test_sequence_epoch_global_gradient_clipping_is_integrated():
    model = _model()
    result = train_epoch(
        model, [((1, 2, 3), (1, 2, 3))],
        Adam(learning_rate=0.001), max_grad_norm=0.5,
    )
    assert result["samples"] == 1
    assert all(parameter.grad is None for parameter in model.parameters)
