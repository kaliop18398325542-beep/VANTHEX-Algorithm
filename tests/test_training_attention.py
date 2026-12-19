from vanthex_algorithm.training import Tensor, LayerNorm, Linear, SelfAttention


def test_layer_norm_forward_and_backward():
    x = Tensor.from_data([[1.0, 2.0, 3.0]], requires_grad=True)
    gamma = Tensor.from_data([1.0, 1.0, 1.0], requires_grad=True)
    beta = Tensor.from_data([0.0, 0.0, 0.0], requires_grad=True)
    y = LayerNorm(gamma, beta)(x)
    assert y.shape == (1, 3)
    assert abs(sum(y.data)) < 1e-8
    y.sum().backward()
    assert x.grad is not None
    assert gamma.grad is not None
    assert beta.grad == (1.0, 1.0, 1.0)


def test_self_attention_forward_and_gradients():
    def linear(in_width, out_width, seed):
        values = [((i + seed) % 7 - 3) * 0.05 for i in range(in_width * out_width)]
        w = Tensor(tuple(values), (in_width, out_width), True)
        b = Tensor((0.0,) * out_width, (out_width,), True)
        return Linear(w, b)
    attention = SelfAttention(
        linear(4, 4, 1), linear(4, 4, 2),
        linear(4, 4, 3), linear(4, 4, 4)
    )
    x = Tensor.from_data([[0.1, 0.2, 0.3, 0.4],
                          [0.4, 0.3, 0.2, 0.1]], requires_grad=True)
    y = attention(x)
    assert y.shape == (2, 4)
    y.mean().backward()
    assert all(p.grad is not None for p in attention.parameters)
    assert x.grad is not None


def test_multi_head_attention_forward_and_backward():
    from vanthex_algorithm.training import MultiHeadSelfAttention, create_sequence_foundation

    model = create_sequence_foundation(
        vocabulary_size=11, model_width=4, max_sequence_length=6,
        num_layers=1, feedforward_width=8, seed=17, num_heads=2, causal=False,
    )
    attention = model.blocks[0].attention
    assert isinstance(attention, MultiHeadSelfAttention)
    assert attention.num_heads == 2
    x = Tensor.from_data([[0.1, 0.2, 0.3, 0.4],
                          [0.4, 0.3, 0.2, 0.1]], requires_grad=True)
    y = attention(x)
    assert y.shape == (2, 4)
    y.mean().backward()
    assert x.grad is not None
    assert all(parameter.grad is not None for parameter in attention.parameters)
