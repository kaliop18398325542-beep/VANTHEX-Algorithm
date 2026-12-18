"""Backend-independent primitives for model training."""

from .autograd import Tensor, numerical_gradient
from .batching import MiniBatchSampler
from .loop import StepMetrics, TrainingLoop
from .losses import cross_entropy_from_logits, mean_squared_error
from .optimizers import AdamW, AdamWState, SGD, clip_grad_norm

__all__ = [
    "Tensor",
    "numerical_gradient",
    "MiniBatchSampler",
    "StepMetrics",
    "TrainingLoop",
    "cross_entropy_from_logits",
    "mean_squared_error",
    "AdamW",
    "AdamWState",
    "SGD",
    "clip_grad_norm",
]
