from vanthex_algorithm.training import (
    Embedding, LayerNorm, Linear, SelfAttention, Tensor, TokenEmbedding,
    TransformerBlock,
)


def _linear(width_in, width_out, seed):
    values = [((i + seed) % 11 - 5) * 0.01 for i in range(width_in * width_out)]
    return Linear(Tensor(tuple(values), (width_in, width_out), True),
                  Tensor((0.0,) * width_out, (width_out,), True))


def _norm(width):
    return LayerNorm(Tensor((1.0,) * width, (width,), True),
                     Tensor((0.0,) * width, (width,), True))


def test_token_embedding_combines_token_and_position_tables():
    token = Embedding(Tensor(tuple([0.1] * 20), (5, 4), True))
    position = Embedding(Tensor(tuple([0.2] * 12), (3, 4), True))
    layer = TokenEmbedding(token, position)
    out = layer((1, 2, 3))
    assert out.shape == (3, 4)
    out.mean().backward()
    assert token.weight.grad is not None
    assert position.weight.grad is not None


def test_transformer_block_forward_and_backward():
    width, hidden = 4, 8
    attention = SelfAttention(
        _linear(width, width, 1), _linear(width, width, 2),
        _linear(width, width, 3), _linear(width, width, 4)
    )
    block = TransformerBlock(
        _norm(width), attention, _norm(width),
        _linear(width, hidden, 5), _linear(hidden, width, 6)
    )
    x = Tensor.from_data([[0.1, 0.2, 0.3, 0.4],
                          [0.4, 0.3, 0.2, 0.1]], requires_grad=True)
    out = block(x)
    assert out.shape == (2, width)
    out.mean().backward()
    assert x.grad is not None
    assert all(parameter.grad is not None for parameter in block.parameters)
