import pytest
from vanthex_algorithm.training.tensor import Tensor


def test_tensor_shape_and_rectangular_validation():
    x = Tensor.from_data([[1, 2], [3, 4]])
    assert x.shape == (2, 2)
    assert x.to_list() == [[1.0, 2.0], [3.0, 4.0]]
    with pytest.raises(ValueError):
        Tensor.from_data([[1, 2], [3]])


def test_elementwise_autodiff_with_shared_graph():
    x = Tensor.from_data([2.0, 3.0], requires_grad=True)
    y = (x * x + x).sum()
    y.backward()
    assert y.data == pytest.approx((18.0,))
    assert x.grad == pytest.approx((5.0, 7.0))


def test_matrix_multiplication_and_gradients():
    a = Tensor.from_data([[1, 2], [3, 4]], requires_grad=True)
    b = Tensor.from_data([[2, 0], [1, 2]], requires_grad=True)
    loss = a.matmul(b).sum()
    loss.backward()
    # d(A @ B)/dA = ones @ B.T; d(A @ B)/dB = A.T @ ones.
    assert a.grad == pytest.approx((2, 3, 2, 3))
    assert b.grad == pytest.approx((4, 4, 6, 6))


def test_mean_relu_gradient():
    x = Tensor.from_data([-2.0, 1.0, 3.0], requires_grad=True)
    y = x.relu().mean()
    y.backward()
    assert y.data[0] == pytest.approx(4.0 / 3.0)
    assert x.grad == pytest.approx((0.0, 1.0/3.0, 1.0/3.0))


def test_non_scalar_backward_requires_seed():
    x = Tensor.from_data([1.0, 2.0], requires_grad=True)
    with pytest.raises(ValueError):
        x.backward()
    x.backward((1.0, 1.0))
    assert x.grad == pytest.approx((1.0, 1.0))


def test_matmul_rejects_bad_shapes():
    with pytest.raises(ValueError):
        Tensor.from_data([1, 2]).matmul(Tensor.from_data([[1], [2]]))


def test_batched_matmul_matches_independent_matrix_products():
    left = Tensor.from_data([
        [[1, 2], [3, 4]],
        [[2, 0], [1, 3]],
    ])
    right = Tensor.from_data([
        [[2, 1], [0, 2]],
        [[1, 4], [2, 0]],
    ])
    result = left.batch_matmul(right)
    expected = [
        Tensor.from_data(left.to_list()[index]).matmul(
            Tensor.from_data(right.to_list()[index])
        ).to_list()
        for index in range(2)
    ]
    assert result.shape == (2, 2, 2)
    assert result.to_list() == expected


def test_batched_matmul_autodiff():
    left = Tensor.from_data([[[1, 2], [3, 4]], [[2, 1], [0, 2]]],
                            requires_grad=True)
    right = Tensor.from_data([[[2, 0], [1, 2]], [[1, 3], [2, 1]]],
                             requires_grad=True)
    left.batch_matmul(right).sum().backward()
    assert left.grad == pytest.approx((2, 3, 2, 3, 4, 3, 4, 3))
    assert right.grad == pytest.approx((4, 4, 6, 6, 2, 2, 2, 2))


def test_batched_matmul_rejects_mismatched_batch_or_inner_dimensions():
    with pytest.raises(ValueError, match="dimensions"):
        Tensor.from_data([[[1, 2]]]).batch_matmul(
            Tensor.from_data([[[1], [2]], [[3], [4]]])
        )
    with pytest.raises(ValueError, match="dimensions"):
        Tensor.from_data([[[1, 2]]]).batch_matmul(
            Tensor.from_data([[[1], [2], [3]]])
        )
