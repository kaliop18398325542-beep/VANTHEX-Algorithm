import pytest

from vanthex_algorithm.training import CausalSelfAttention, Linear, Tensor


def _identity(width):
    return Linear(
        Tensor.from_data([[1.0 if i == j else 0.0 for j in range(width)]
                          for i in range(width)], requires_grad=True),
        Tensor.from_data([0.0] * width, requires_grad=True),
    )


def _attention(width=2):
    return CausalSelfAttention(
        _identity(width), _identity(width), _identity(width), _identity(width)
    )


def test_causal_attention_first_position_cannot_see_future_tokens():
    attention = _attention()
    first = Tensor.from_data([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    changed_future = Tensor.from_data([[1.0, 2.0], [30.0, -40.0], [-50.0, 60.0]])

    original = attention(first)
    changed = attention(changed_future)

    assert original.data[:2] == pytest.approx(changed.data[:2])
    assert original.data[:2] == pytest.approx((1.0, 2.0))


def test_causal_attention_allows_past_context_and_backpropagates():
    attention = _attention()
    inputs = Tensor.from_data([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    output = attention(inputs)
    output.sum().backward()

    assert output.data[2:] != pytest.approx((0.0, 1.0))
    assert inputs.grad is not None
    assert all(value == value for value in inputs.grad)


def test_causal_attention_rejects_non_matrix_inputs():
    with pytest.raises(ValueError):
        _attention()(Tensor.from_data([1.0, 2.0]))


def test_multi_head_causal_attention_blocks_future_tokens():
    from vanthex_algorithm.training import MultiHeadSelfAttention, create_sequence_foundation

    model = create_sequence_foundation(
        vocabulary_size=12, model_width=4, max_sequence_length=6,
        num_layers=1, feedforward_width=8, seed=23, num_heads=2, causal=True,
    )
    attention = model.blocks[0].attention
    assert isinstance(attention, MultiHeadSelfAttention)
    first = Tensor.from_data([[1.0, 2.0, 3.0, 4.0],
                               [2.0, 3.0, 4.0, 5.0],
                               [3.0, 4.0, 5.0, 6.0]])
    changed = Tensor.from_data([[1.0, 2.0, 3.0, 4.0],
                                [20.0, -30.0, 40.0, -50.0],
                                [-60.0, 70.0, -80.0, 90.0]])
    original_output = attention(first, causal=True)
    changed_output = attention(changed, causal=True)
    assert original_output.data[:4] == pytest.approx(changed_output.data[:4])


def test_multi_head_factory_rejects_non_divisible_width():
    from vanthex_algorithm.training import create_sequence_foundation

    with pytest.raises(ValueError, match="divisible"):
        create_sequence_foundation(model_width=5, num_heads=2)
