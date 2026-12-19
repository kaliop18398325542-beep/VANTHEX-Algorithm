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
