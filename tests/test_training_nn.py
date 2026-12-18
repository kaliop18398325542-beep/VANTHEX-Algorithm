import pytest

from vanthex_algorithm.training import Adam, Embedding, Linear, Tensor, train_step


def test_linear_forward_and_backward_with_bias_broadcast():
    x = Tensor.from_data([[1.0, 2.0], [3.0, 4.0]])
    weight = Tensor.from_data([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    bias = Tensor.from_data([0.5, -0.5], requires_grad=True)
    layer = Linear(weight, bias)
    y = layer(x).sum()
    y.backward()
    assert y.data == pytest.approx((10.0,))
    assert weight.grad == pytest.approx((4.0, 4.0, 6.0, 6.0))
    assert bias.grad == pytest.approx((2.0, 2.0))


def test_embedding_accumulates_repeated_indices():
    table = Tensor.from_data([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    result = Embedding(table)([1, 0, 1]).sum()
    result.backward()
    assert table.grad == pytest.approx((1.0, 1.0, 2.0, 2.0))


def test_train_step_updates_parameters_and_clears_gradients():
    weight = Tensor.from_data([[1.0]], requires_grad=True)
    bias = Tensor.from_data([0.0], requires_grad=True)
    x = Tensor.from_data([[2.0]])
    target = Tensor.from_data([[0.0]])
    prediction = Linear(weight, bias)(x)
    loss = ((prediction - target) * (prediction - target)).mean()
    before = loss.data[0]
    reported = train_step(loss, (weight, bias), Adam(learning_rate=0.1))
    assert reported == pytest.approx(before)
    assert weight.data[0] < 1.0
    assert bias.data[0] < 0.0
    assert weight.grad is None and bias.grad is None


def test_linear_rejects_bad_dimensions():
    with pytest.raises(ValueError):
        Linear(Tensor.from_data([1.0], requires_grad=True))
