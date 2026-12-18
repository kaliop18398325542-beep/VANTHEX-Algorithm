"""Backend-independent primitives for model training."""

from .losses import cross_entropy_from_logits, mean_squared_error
from .optimizers import AdamW, AdamWState, SGD, clip_grad_norm

__all__ = [
    "cross_entropy_from_logits",
    "mean_squared_error",
    "AdamW",
    "AdamWState",
    "SGD",
    "clip_grad_norm",
]
