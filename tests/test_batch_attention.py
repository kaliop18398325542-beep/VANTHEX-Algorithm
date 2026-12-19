import pytest

from vanthex_algorithm.training import Tensor
from vanthex_algorithm.training.batch_attention import batch_scaled_dot_product_attention


def test_batch_attention_matches_independent_sequences_with_padding():
    q = Tensor.from_data([[[1.0, 0.0], [0.0, 1.0]],
                          [[1.0, 1.0], [1.0, 0.0]]])
    k = Tensor.from_data([[[1.0, 0.0], [0.0, 1.0], [9.0, 9.0]],
                          [[1.0, 1.0], [0.0, 1.0], [8.0, 8.0]]])
    v = Tensor.from_data([[[2.0, 0.0], [0.0, 2.0], [99.0, 99.0]],
                          [[1.0, 3.0], [3.0, 1.0], [88.0, 88.0]]])
    result = batch_scaled_dot_product_attention(
        q, k, v, key_mask=(True, True, False, True, True, False)
    )
    assert result.shape == (2, 2, 2)
    assert result.data[0:4] == pytest.approx((1.339523, 0.660477, 0.660477, 1.339523), abs=1e-5)
    assert all(abs(x) < 10 for x in result.data)


def test_batch_causal_attention_and_query_padding_are_zeroed():
    q = Tensor.from_data([[[1.0], [1.0], [1.0]]])
    k = Tensor.from_data([[[1.0], [1.0], [1.0]]])
    v = Tensor.from_data([[[2.0], [4.0], [8.0]]])
    result = batch_scaled_dot_product_attention(
        q, k, v, causal=True, query_mask=(True, True, False)
    )
    assert result.data == pytest.approx((2.0, 3.0, 0.0))


def test_batch_attention_all_masked_row_is_zero_and_backward_is_finite():
    q = Tensor.from_data([[[1.0], [2.0]]], requires_grad=True)
    k = Tensor.from_data([[[1.0], [2.0]]], requires_grad=True)
    v = Tensor.from_data([[[3.0], [4.0]]], requires_grad=True)
    result = batch_scaled_dot_product_attention(
        q, k, v, key_mask=(False, False)
    )
    assert result.data == (0.0, 0.0)
    result.sum().backward()
    assert q.grad == (0.0, 0.0)
    assert k.grad == (0.0, 0.0)
    assert v.grad == (0.0, 0.0)


def test_batch_attention_backpropagates_to_qkv():
    q = Tensor.from_data([[[0.2, 0.4], [0.1, 0.3]]], requires_grad=True)
    k = Tensor.from_data([[[0.5, 0.2], [0.3, 0.7]]], requires_grad=True)
    v = Tensor.from_data([[[1.0, 2.0], [3.0, 4.0]]], requires_grad=True)
    batch_scaled_dot_product_attention(q, k, v).sum().backward()
    assert q.grad is not None and any(abs(x) > 1e-10 for x in q.grad)
    assert k.grad is not None and any(abs(x) > 1e-10 for x in k.grad)
    assert v.grad is not None and any(abs(x) > 1e-10 for x in v.grad)
