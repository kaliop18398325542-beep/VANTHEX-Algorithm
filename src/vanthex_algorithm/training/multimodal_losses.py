"""Differentiable objectives for multimodal representation training.

All losses return scalar Tensor objects and implement reverse-mode gradients.
This is a small CPU reference, not a replacement for large-batch GPU losses.
"""
from __future__ import annotations

import math

from .tensor import Tensor


def feature_reconstruction_loss(predictions: Tensor, targets: Tensor) -> Tensor:
    """Mean squared feature reconstruction error; targets are treated as constants."""
    if not isinstance(predictions, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("predictions and targets must be Tensor instances")
    if predictions.shape != targets.shape or predictions.ndim not in (1, 2):
        raise ValueError("reconstruction tensors must have matching 1-D or 2-D shapes")
    if not predictions.requires_grad:
        raise ValueError("predictions must require gradients")
    fixed_targets = Tensor(targets.data, targets.shape, False)
    difference = predictions - fixed_targets
    return (difference * difference).mean()


def cross_modal_contrastive_loss(
    left: Tensor,
    right: Tensor,
    *,
    temperature: float = 0.07,
) -> Tensor:
    """Symmetric paired InfoNCE over aligned rows using cosine similarity.

    Row i in left and row i in right form a positive pair; all other rows in
    the batch are negatives. A batch of at least two pairs is required.
    """
    if not isinstance(left, Tensor) or not isinstance(right, Tensor):
        raise TypeError("left and right embeddings must be Tensor instances")
    if left.ndim != 2 or right.ndim != 2 or left.shape != right.shape:
        raise ValueError("paired embeddings must have matching [batch, width] shapes")
    batch, width = left.shape
    if batch < 2 or width == 0:
        raise ValueError("contrastive loss requires at least two non-empty pairs")
    if not left.requires_grad and not right.requires_grad:
        raise ValueError("at least one embedding tensor must require gradients")
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
        raise ValueError("temperature must be finite and positive")
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")

    left_norms = []
    right_norms = []
    for row in range(batch):
        left_row = left.data[row * width:(row + 1) * width]
        right_row = right.data[row * width:(row + 1) * width]
        left_norms.append(math.sqrt(sum(value * value for value in left_row)))
        right_norms.append(math.sqrt(sum(value * value for value in right_row)))
    if any(value == 0.0 for value in left_norms + right_norms):
        raise ValueError("contrastive embeddings must have non-zero norms")

    similarities = [[0.0] * batch for _ in range(batch)]
    for i in range(batch):
        for j in range(batch):
            dot = sum(
                left.data[i * width + k] * right.data[j * width + k]
                for k in range(width)
            )
            similarities[i][j] = dot / (left_norms[i] * right_norms[j])

    logits = [[value / temperature for value in row] for row in similarities]

    def row_softmax(row):
        peak = max(row)
        exps = [math.exp(value - peak) for value in row]
        total = sum(exps)
        return [value / total for value in exps], peak + math.log(total)

    left_probabilities = []
    left_log_partitions = []
    for row in logits:
        probabilities, log_partition = row_softmax(row)
        left_probabilities.append(probabilities)
        left_log_partitions.append(log_partition)

    right_probabilities = [[0.0] * batch for _ in range(batch)]
    right_log_partitions = []
    for column in range(batch):
        probabilities, log_partition = row_softmax(
            [logits[row][column] for row in range(batch)]
        )
        right_log_partitions.append(log_partition)
        for row in range(batch):
            right_probabilities[column][row] = probabilities[row]

    loss_value = -0.5 / batch * sum(
        (logits[index][index] - left_log_partitions[index])
        + (logits[index][index] - right_log_partitions[index])
        for index in range(batch)
    )
    output = Tensor((loss_value,), (), left.requires_grad or right.requires_grad)
    output._parents = (left, right)

    def backward():
        if output.grad is None:
            return
        grad_left = [0.0] * len(left.data)
        grad_right = [0.0] * len(right.data)
        scale = 0.5 / batch / temperature
        for i in range(batch):
            for j in range(batch):
                target = 1.0 if i == j else 0.0
                grad_similarity = scale * (
                    left_probabilities[i][j] - target
                    + right_probabilities[j][i] - target
                ) * output.grad[0]
                cosine = similarities[i][j]
                for k in range(width):
                    left_value = left.data[i * width + k]
                    right_value = right.data[j * width + k]
                    if left.requires_grad:
                        grad_left[i * width + k] += grad_similarity * (
                            right_value / (left_norms[i] * right_norms[j])
                            - cosine * left_value / (left_norms[i] ** 2)
                        )
                    if right.requires_grad:
                        grad_right[j * width + k] += grad_similarity * (
                            left_value / (left_norms[i] * right_norms[j])
                            - cosine * right_value / (right_norms[j] ** 2)
                        )
        if left.requires_grad:
            left._accumulate(grad_left)
        if right.requires_grad:
            right._accumulate(grad_right)

    output._backward = backward
    return output


def temporal_smoothness_loss(
    sequence: Tensor,
    timestamps: tuple[float, ...] | list[float],
) -> Tensor:
    """Penalize squared feature velocity between strictly ordered timestamps.

    This is an explicit smoothness prior, not a universal temporal objective:
    use it only where rapid feature changes are expected to be uncommon.
    """
    if not isinstance(sequence, Tensor) or sequence.ndim != 2:
        raise ValueError("sequence must be a 2-D [tokens, features] Tensor")
    rows, width = sequence.shape
    if rows < 2 or width == 0:
        raise ValueError("temporal smoothness requires at least two non-empty tokens")
    if not sequence.requires_grad:
        raise ValueError("sequence must require gradients")
    times = tuple(timestamps)
    if len(times) != rows:
        raise ValueError("timestamps must match sequence length")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in times
    ):
        raise ValueError("timestamps must be finite numeric seconds")
    times = tuple(float(value) for value in times)
    if any(times[index] >= times[index + 1] for index in range(rows - 1)):
        raise ValueError("timestamps must be strictly increasing")

    denominator = (rows - 1) * width
    differences = []
    loss_value = 0.0
    for row in range(rows - 1):
        delta_time = times[row + 1] - times[row]
        inverse_dt_squared = 1.0 / (delta_time * delta_time)
        for col in range(width):
            difference = (
                sequence.data[(row + 1) * width + col]
                - sequence.data[row * width + col]
            )
            differences.append((row, col, difference, inverse_dt_squared))
            loss_value += difference * difference * inverse_dt_squared
    loss_value /= denominator
    output = Tensor((loss_value,), (), True)
    output._parents = (sequence,)

    def backward():
        if output.grad is None:
            return
        gradient = [0.0] * len(sequence.data)
        scale = 2.0 * output.grad[0] / denominator
        for row, col, difference, inverse_dt_squared in differences:
            value = scale * difference * inverse_dt_squared
            gradient[row * width + col] -= value
            gradient[(row + 1) * width + col] += value
        sequence._accumulate(gradient)

    output._backward = backward
    return output



def combine_multimodal_losses(
    losses: dict[str, Tensor],
    weights: dict[str, float],
) -> Tensor:
    """Combine named scalar objectives with explicit non-negative coefficients."""
    from collections.abc import Mapping

    if not isinstance(losses, Mapping) or not losses:
        raise ValueError("losses must be a non-empty mapping")
    if not isinstance(weights, Mapping) or set(weights) != set(losses):
        raise ValueError("weights must define exactly the same objective names")
    total = None
    for name, value in losses.items():
        if not isinstance(name, str) or not name:
            raise ValueError("objective names must be non-empty strings")
        if not isinstance(value, Tensor) or value.shape != ():
            raise ValueError(f"objective {name!r} must be a scalar Tensor")
        weight = weights[name]
        if (not isinstance(weight, (int, float)) or isinstance(weight, bool)
                or not math.isfinite(weight) or weight < 0):
            raise ValueError(f"weight for {name!r} must be finite and non-negative")
        if weight == 0:
            continue
        if not value.requires_grad:
            raise ValueError(f"active objective {name!r} must require gradients")
        term = value.scale(float(weight))
        total = term if total is None else total + term
    if total is None:
        raise ValueError("at least one objective weight must be positive")
    return total
