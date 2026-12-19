import pytest

from vanthex_algorithm.training.autograd import Tensor, numerical_gradient


def test_scalar_chain_rule_and_gradient_accumulation():
    x = Tensor(3.0, requires_grad=True)
    y = x * x + 2 * x
    y.backward()
    assert y.item() == pytest.approx(15.0)
    assert x.grad == pytest.approx((8.0,))


def test_vector_mean_relu_and_scalar_broadcast():
    x = Tensor([-2.0, 1.0, 3.0], requires_grad=True)
    loss = (x.relu() * 2.0).mean()
    loss.backward()
    assert loss.item() == pytest.approx(8.0 / 3.0)
    assert x.grad == pytest.approx((0.0, 2.0 / 3.0, 2.0 / 3.0))


def test_matrix_multiplication_backward():
    left = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    right = Tensor([[2.0], [1.0]], requires_grad=True)
    left.matmul(right).sum().backward()
    assert left.grad == pytest.approx((2.0, 1.0, 2.0, 1.0))
    assert right.grad == pytest.approx((4.0, 6.0))


def test_gradient_matches_central_finite_difference():
    point = [0.4, -0.7, 1.2]
    x = Tensor(point, requires_grad=True)
    objective = ((x * x) + 3.0 * x).mean()
    objective.backward()
    expected = numerical_gradient(
        lambda values: sum(value * value + 3.0 * value for value in values) / len(values),
        point,
    )
    assert x.grad == pytest.approx(expected, rel=1e-6, abs=1e-7)


def test_shared_subgraph_and_repeated_backward_after_zero_grad():
    x = Tensor(2.0, requires_grad=True)
    shared = x * x
    (shared + shared).backward()
    assert x.grad == pytest.approx((8.0,))
    x.zero_grad()
    (shared + 1.0).backward()
    assert x.grad == pytest.approx((4.0,))


def test_validation_for_shapes_and_domains():
    with pytest.raises(ValueError):
        Tensor([[1.0, 2.0], [3.0]])
    with pytest.raises(ValueError):
        Tensor([1.0, 2.0], requires_grad=True).backward()
    with pytest.raises(ValueError):
        Tensor([-1.0]).log()
    with pytest.raises(ValueError):
        Tensor([[1.0, 2.0]], requires_grad=True).matmul(Tensor([[1.0, 2.0]]))
    with pytest.raises(ZeroDivisionError):
        Tensor(1.0) / 0.0
