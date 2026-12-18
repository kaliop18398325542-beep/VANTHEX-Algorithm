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
