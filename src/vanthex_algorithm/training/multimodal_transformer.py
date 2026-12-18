"""Sequence-level Transformer fusion for four modality feature adapters."""
from __future__ import annotations

from dataclasses import dataclass

from .multimodal import MODALITIES, MultimodalFoundation
from .nn import Linear, TransformerBlock
from .tensor import Tensor


def _stack_rows(items: tuple[Tensor, ...]) -> Tensor:
    if len(items) != len(MODALITIES) or any(item.ndim != 2 or item.shape[0] != 1 for item in items):
        raise ValueError("expected four modality tensors, each shaped [1, features]")
    width = items[0].shape[1]
    if any(item.shape[1] != width for item in items):
        raise ValueError("all modality tokens must have the same feature width")
    out = Tensor(tuple(value for item in items for value in item.data),
                 (len(items), width), any(item.requires_grad for item in items))
    out._parents = items

    def backward():
        if out.grad is None:
            return
        for index, item in enumerate(items):
            if item.requires_grad:
                item._accumulate(out.grad[index * width:(index + 1) * width])

    out._backward = backward
    return out


def _mean_pool_rows(inputs: Tensor) -> Tensor:
    if inputs.ndim != 2 or inputs.shape[0] == 0:
        raise ValueError("mean pooling expects a non-empty [sequence, features] tensor")
    rows, width = inputs.shape
    values = tuple(
        sum(inputs.data[row * width + col] for row in range(rows)) / rows
        for col in range(width)
    )
    out = Tensor(values, (1, width), inputs.requires_grad)
    out._parents = (inputs,)

    def backward():
        if out.grad is not None and inputs.requires_grad:
            inputs._accumulate(
                out.grad[col] / rows
                for _row in range(rows) for col in range(width)
            )

    out._backward = backward
    return out


@dataclass
class MultimodalTransformerFusion:
    """Encode four modality tokens jointly, then pool to a shared representation.

    The current tensor backend is 2-D, so this first implementation handles
    one synchronized sample at a time. It does not claim batched sequence
    support, raw-media encoding, or pretrained multimodal understanding.
    """
    adapters: MultimodalFoundation
    blocks: tuple[TransformerBlock, ...]
    output: Linear

    def __post_init__(self):
        self.blocks = tuple(self.blocks)
        if not self.blocks:
            raise ValueError("at least one TransformerBlock is required")
        width = self.blocks[0].norm1.gamma.shape[0]
        if self.adapters.branches[MODALITIES[0]].weight.shape[1] != width:
            raise ValueError("adapter latent width must match Transformer width")
        if self.output.weight.shape[0] != width:
            raise ValueError("output projection input width must match Transformer width")
        if any(block.norm1.gamma.shape[0] != width for block in self.blocks):
            raise ValueError("all Transformer blocks must use the same model width")

    @property
    def parameters(self) -> tuple[Tensor, ...]:
        # The adapters' original fusion/output MLP is bypassed: only modality
        # projection branches participate in this sequence-fusion graph.
        values = []
        for modality in MODALITIES:
            values.extend(self.adapters.branches[modality].parameters)
        for block in self.blocks:
            values.extend(block.parameters)
        values.extend(self.output.parameters)
        unique, seen = [], set()
        for parameter in values:
            if id(parameter) not in seen:
                seen.add(id(parameter))
                unique.append(parameter)
        return tuple(unique)

    def __call__(self, inputs: dict[str, Tensor]) -> Tensor:
        if not isinstance(inputs, dict) or set(inputs) != set(MODALITIES):
            raise ValueError("inputs must contain exactly vision, audio, spatial and video")
        tokens = []
        for modality in MODALITIES:
            value = inputs[modality]
            if not isinstance(value, Tensor) or value.shape != (1, 16):
                raise ValueError(f"{modality} input must have shape [1, 16]")
            tokens.append(self.adapters.branches[modality](value).relu())
        hidden = _stack_rows(tuple(tokens))
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(_mean_pool_rows(hidden))
