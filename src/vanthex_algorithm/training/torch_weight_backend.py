"""Optional PyTorch destination for streamed Safetensors model weights.

This module is intentionally isolated from the dependency-free reference core.
Install the optional extra with: pip install 'vanthex-algorithm[torch]'.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .model_profile import SequenceModelDimensions, sequence_parameter_layout
from .parameter_layout import stream_safetensors_model_checkpoint


@dataclass
class TorchWeightStore:
    """Preallocated PyTorch FP16 tensors populated by bounded checkpoint chunks.

    The store allocates one destination tensor per canonical model parameter.
    The source checkpoint is streamed in chunks; no full Python-side tensor
    copies are created. Device memory still must be large enough for the model.
    """

    dimensions: SequenceModelDimensions
    device: str = "cpu"

    def __post_init__(self) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "TorchWeightStore requires the optional dependency; "
                "install vanthex-algorithm[torch]"
            ) from exc
        self._torch = torch
        self._specs = {spec.name: spec for spec in sequence_parameter_layout(self.dimensions)}
        self.tensors: dict[str, Any] = {
            spec.name: torch.empty(
                spec.shape, dtype=torch.float16, device=self.device
            )
            for spec in self._specs.values()
        }
        self._written: dict[str, int] = {name: 0 for name in self._specs}
        self._closed = False

    def accept_chunk(
        self,
        name: str,
        shape: tuple[int, ...],
        element_offset: int,
        values: tuple[float, ...],
    ) -> None:
        """Copy one validated stream chunk into its preallocated destination."""
        if self._closed:
            raise RuntimeError("weight store is already finalized")
        if name not in self._specs:
            raise ValueError(f"unexpected model parameter: {name}")
        spec = self._specs[name]
        if shape != spec.shape:
            raise ValueError(f"shape mismatch for model parameter: {name}")
        if not isinstance(element_offset, int) or isinstance(element_offset, bool):
            raise ValueError("element_offset must be an integer")
        if element_offset != self._written[name]:
            raise ValueError(f"non-contiguous weight chunks for parameter: {name}")
        if not values:
            raise ValueError("weight chunks must not be empty")
        end = element_offset + len(values)
        if end > spec.parameter_count:
            raise ValueError(f"too many values for model parameter: {name}")
        source = self._torch.tensor(values, dtype=self._torch.float16, device=self.device)
        destination = self.tensors[name].view(-1)
        destination[element_offset:end].copy_(source)
        self._written[name] = end

    def finalize(self) -> dict[str, Any]:
        """Require every model parameter to be completely populated."""
        if self._closed:
            raise RuntimeError("weight store is already finalized")
        incomplete = {
            name: (self._written[name], spec.parameter_count)
            for name, spec in self._specs.items()
            if self._written[name] != spec.parameter_count
        }
        if incomplete:
            raise ValueError(f"incomplete model weights: {incomplete}")
        self._closed = True
        return dict(self.tensors)


def load_torch_safetensors_checkpoint(
    directory: str,
    dimensions: SequenceModelDimensions,
    *,
    device: str = "cpu",
    chunk_values: int = 8192,
) -> dict[str, Any]:
    """Validate and stream a sharded checkpoint into PyTorch FP16 tensors."""
    store = TorchWeightStore(dimensions, device=device)
    stream_safetensors_model_checkpoint(
        directory, dimensions, store.accept_chunk, chunk_values=chunk_values
    )
    return store.finalize()


def build_torch_sequence_foundation(
    weights: dict[str, Any],
    dimensions: SequenceModelDimensions,
    *,
    trainable: bool = True,
):
    """Build a real PyTorch causal Transformer from a validated named weight map.

    Parameter storage follows VANTHEX's canonical [in_features, out_features]
    layout. Forward uses batched matrix multiplication and PyTorch kernels.
    The returned object is a torch.nn.Module and supports autograd/optimizers.
    """
    try:
        import torch
        from torch import nn
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError(
            "build_torch_sequence_foundation requires vanthex-algorithm[torch]"
        ) from exc

    if not isinstance(dimensions, SequenceModelDimensions):
        raise TypeError("dimensions must be SequenceModelDimensions")
    expected = {spec.name: spec.shape for spec in sequence_parameter_layout(dimensions)}
    if not isinstance(weights, dict) or set(weights) != set(expected):
        raise ValueError("weights must contain exactly the canonical model parameters")

    parameters = nn.ParameterDict()
    for name, shape in expected.items():
        tensor = weights[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"weight {name} must be a torch.Tensor")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"weight shape mismatch for {name}")
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError(f"unsupported weight dtype for {name}")
        key = name.replace(".", "__")
        parameter_tensor = tensor.detach()
        # Keep inference checkpoints compact, but train FP16/BF16-loaded
        # checkpoints with FP32 master parameters and optimizer state.
        if trainable and parameter_tensor.dtype in (torch.float16, torch.bfloat16):
            parameter_tensor = parameter_tensor.to(dtype=torch.float32)
        parameters[key] = nn.Parameter(parameter_tensor, requires_grad=trainable)

    class TorchSequenceFoundation(nn.Module):
        def __init__(self):
            super().__init__()
            self.parameters_by_name = parameters
            self.dimensions = dimensions

        def parameter(self, name: str):
            return self.parameters_by_name[name.replace(".", "__")]

        @staticmethod
        def linear(inputs, prefix, owner):
            weight = owner.parameter(prefix + ".weight")
            bias = owner.parameter(prefix + ".bias")
            return torch.matmul(inputs, weight) + bias

        def forward(self, token_ids, *, return_hidden=False):
            if not isinstance(token_ids, torch.Tensor):
                token_ids = torch.as_tensor(token_ids, dtype=torch.long)
            if token_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("token_ids must use an integer tensor dtype")
            if token_ids.ndim == 1:
                token_ids = token_ids.unsqueeze(0)
                squeeze_batch = True
            elif token_ids.ndim == 2:
                squeeze_batch = False
            else:
                raise ValueError("token_ids must have shape [sequence] or [batch, sequence]")
            batch, length = token_ids.shape
            if batch < 1 or length < 1 or length > dimensions.max_sequence_length:
                raise ValueError("input sequence length is outside model capacity")
            if torch.any(token_ids < 0) or torch.any(token_ids >= dimensions.vocabulary_size):
                raise ValueError("token id is outside the vocabulary")
            device = self.parameter("embedding.token.weight").device
            token_ids = token_ids.to(device=device, dtype=torch.long)
            token_table = self.parameter("embedding.token.weight")
            position_table = self.parameter("embedding.position.weight")
            hidden = functional.embedding(token_ids, token_table)
            positions = torch.arange(length, device=device)
            hidden = hidden + functional.embedding(positions, position_table)
            for layer in range(dimensions.num_layers):
                prefix = f"blocks.{layer}"
                normalized = functional.layer_norm(
                    hidden,
                    (dimensions.model_width,),
                    self.parameter(prefix + ".norm1.gamma"),
                    self.parameter(prefix + ".norm1.beta"),
                    eps=1e-5,
                )
                if dimensions.num_heads == 1:
                    head_prefix = prefix + ".attention"
                    query = self.linear(normalized, head_prefix + ".query", self).unsqueeze(1)
                    key = self.linear(normalized, head_prefix + ".key", self).unsqueeze(1)
                    value = self.linear(normalized, head_prefix + ".value", self).unsqueeze(1)
                    attended = functional.scaled_dot_product_attention(
                        query, key, value, dropout_p=0.0, is_causal=True
                    ).squeeze(1)
                    attended_values = self.linear(attended, head_prefix + ".output", self)
                else:
                    queries, keys, values = [], [], []
                    output_weights, output_biases = [], []
                    for head in range(dimensions.num_heads):
                        head_prefix = prefix + f".attention.heads.{head}"
                        queries.append(self.linear(normalized, head_prefix + ".query", self))
                        keys.append(self.linear(normalized, head_prefix + ".key", self))
                        values.append(self.linear(normalized, head_prefix + ".value", self))
                        output_weights.append(self.parameter(head_prefix + ".output.weight"))
                        output_biases.append(self.parameter(head_prefix + ".output.bias"))
                    query = torch.stack(queries, dim=1)
                    key = torch.stack(keys, dim=1)
                    value = torch.stack(values, dim=1)
                    attended = functional.scaled_dot_product_attention(
                        query, key, value, dropout_p=0.0, is_causal=True
                    )
                    head_output = torch.einsum(
                        "bhld,hde->bhle", attended, torch.stack(output_weights)
                    )
                    head_output = head_output + torch.stack(output_biases)[None, :, None, :]
                    joined = head_output.permute(0, 2, 1, 3).contiguous().view(
                        batch, length, dimensions.model_width
                    )
                    attended_values = self.linear(
                        joined, prefix + ".attention.output", self
                    )
                hidden = hidden + attended_values
                normalized = functional.layer_norm(
                    hidden,
                    (dimensions.model_width,),
                    self.parameter(prefix + ".norm2.gamma"),
                    self.parameter(prefix + ".norm2.beta"),
                    eps=1e-5,
                )
                fed = torch.relu(self.linear(normalized, prefix + ".feedforward_in", self))
                fed = self.linear(fed, prefix + ".feedforward_out", self)
                hidden = hidden + fed
            if return_hidden:
                return hidden.squeeze(0) if squeeze_batch else hidden
            logits = torch.matmul(hidden, self.parameter("output.weight"))
            logits = logits + self.parameter("output.bias")
            return logits.squeeze(0) if squeeze_batch else logits

    return TorchSequenceFoundation()


def train_torch_sequence_step(
    model,
    input_ids,
    target_ids,
    optimizer,
    *,
    max_grad_norm: float | None = 1.0,
    scheduler=None,
) -> dict[str, float | int]:
    """Run one next-token training step for a TorchSequenceFoundation.

    Inputs and targets may be [sequence] or [batch, sequence]. The function
    validates targets and finite gradients before optimizer.step(), applies
    global L2 clipping, and optionally advances a VANTHEX warmup/cosine
    scheduler. It returns token-averaged cross entropy and gradient norm.
    """
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError(
            "train_torch_sequence_step requires vanthex-algorithm[torch]"
        ) from exc

    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer")
    if max_grad_norm is not None:
        if (not isinstance(max_grad_norm, (int, float)) or
                isinstance(max_grad_norm, bool) or
                not torch.isfinite(torch.tensor(float(max_grad_norm))).item() or
                max_grad_norm <= 0):
            raise ValueError("max_grad_norm must be finite and positive or None")
    parameter = next(model.parameters(), None)
    if parameter is None:
        raise ValueError("model must expose trainable parameters")
    device = parameter.device
    inputs = torch.as_tensor(input_ids, dtype=torch.long, device=device)
    targets = torch.as_tensor(target_ids, dtype=torch.long, device=device)
    if inputs.ndim == 1:
        inputs = inputs.unsqueeze(0)
    if targets.ndim == 1:
        targets = targets.unsqueeze(0)
    if inputs.ndim != 2 or targets.shape != inputs.shape:
        raise ValueError("input_ids and target_ids must have matching [batch, sequence] shapes")
    if inputs.numel() == 0:
        raise ValueError("training batch must not be empty")
    dimensions = getattr(model, "dimensions", None)
    if dimensions is None:
        raise TypeError("model must be a VANTHEX TorchSequenceFoundation")
    if inputs.shape[1] > dimensions.max_sequence_length:
        raise ValueError("training sequence exceeds model position capacity")
    if (torch.any(inputs < 0) or torch.any(inputs >= dimensions.vocabulary_size) or
            torch.any(targets < 0) or torch.any(targets >= dimensions.vocabulary_size)):
        raise ValueError("input or target token is outside the vocabulary")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = functional.cross_entropy(
        logits.reshape(-1, dimensions.vocabulary_size),
        targets.reshape(-1),
        reduction="mean",
    )
    if not torch.isfinite(loss).item():
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("training loss is non-finite")
    loss.backward()
    parameters = [value for value in model.parameters() if value.grad is not None]
    if not parameters:
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("no model gradients were produced")
    if any(not torch.isfinite(value.grad).all().item() for value in parameters):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("training gradients contain non-finite values")
    if max_grad_norm is None:
        grad_norm = torch.linalg.vector_norm(torch.stack([
            torch.linalg.vector_norm(value.grad.detach().float()) for value in parameters
        ])).item()
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            parameters, float(max_grad_norm), error_if_nonfinite=True
        ).item()
    if scheduler is not None:
        if not hasattr(scheduler, "step"):
            optimizer.zero_grad(set_to_none=True)
            raise TypeError("scheduler must provide step()")
        learning_rate = scheduler.step()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
    optimizer.step()
    return {
        "loss": float(loss.detach().item()),
        "tokens": int(targets.numel()),
        "grad_norm": float(grad_norm),
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
    }
