"""Model-training primitives, autodiff tensors and differentiable layers."""
from .tensor import Tensor
from .nn import Embedding, Linear, train_step
from .core import (
    Adam,
    SGD,
    clip_grad_norm,
    cross_entropy_from_logits,
    linear_warmup_cosine,
    mean_squared_error,
    softmax,
)

__all__ = [
    "Tensor", "Linear", "Embedding", "train_step",
    "Adam", "SGD", "clip_grad_norm", "cross_entropy_from_logits",
    "linear_warmup_cosine", "mean_squared_error", "softmax",
]
