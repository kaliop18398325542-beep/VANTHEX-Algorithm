from vanthex_algorithm.training import (
    ByteTokenizer, Embedding, LayerNorm, Linear, SequenceFoundation,
    SelfAttention, TokenEmbedding, TransformerBlock, Tensor,
    autoregressive_generate,
)


def _linear(rows, cols, *, identity=False):
    values = [
        [1.0 if identity and i == j else 0.01 for j in range(cols)]
        for i in range(rows)
    ]
    return Linear(
        Tensor.from_data(values, requires_grad=True),
        Tensor.from_data([0.0] * cols, requires_grad=True),
    )


def _tiny_model(*, causal):
    width, vocab, context = 2, ByteTokenizer.VOCAB_SIZE, 8
    embedding = TokenEmbedding(
        Embedding(Tensor.from_data([[0.02 * (i + j + 1) for j in range(width)]
                                    for i in range(vocab)], requires_grad=True)),
        Embedding(Tensor.from_data([[0.01 * (i + j + 1) for j in range(width)]
                                    for i in range(context)], requires_grad=True)),
    )
    norm1 = LayerNorm(Tensor.from_data([1.0, 1.0], requires_grad=True),
                      Tensor.from_data([0.0, 0.0], requires_grad=True))
    norm2 = LayerNorm(Tensor.from_data([1.0, 1.0], requires_grad=True),
                      Tensor.from_data([0.0, 0.0], requires_grad=True))
    attention = SelfAttention(
        _linear(width, width, identity=True),
        _linear(width, width, identity=True),
        _linear(width, width, identity=True),
        _linear(width, width, identity=True),
    )
    block = TransformerBlock(
        norm1, attention, norm2,
        _linear(width, width, identity=True),
        _linear(width, width, identity=True),
    )
    output_weight = Tensor.from_data(
        [[0.001 * (i + j + 1) for j in range(vocab)] for i in range(width)],
        requires_grad=True,
    )
    output_bias = Tensor.from_data([0.0] * vocab, requires_grad=True)
    return SequenceFoundation(
        embedding, (block,), output_weight, output_bias, causal=causal
    )


def test_sequence_foundation_causal_mode_and_greedy_generation():
    model = _tiny_model(causal=True)
    generated = autoregressive_generate(
        model, [1, 3, 4], max_new_tokens=3, temperature=0.0
    )
    assert len(generated) == 6
    assert generated[:3] == [1, 3, 4]


def test_generation_rejects_bidirectional_model():
    model = _tiny_model(causal=False)
    try:
        autoregressive_generate(model, [1], max_new_tokens=1)
    except ValueError as error:
        assert "causal=True" in str(error)
    else:
        raise AssertionError("bidirectional model must not be used for generation")


def test_sampling_is_reproducible_with_seed():
    model = _tiny_model(causal=True)
    kwargs = dict(max_new_tokens=4, temperature=0.8, top_k=5, seed=17)
    assert autoregressive_generate(model, [1, 3], **kwargs) == (
        autoregressive_generate(model, [1, 3], **kwargs)
    )
