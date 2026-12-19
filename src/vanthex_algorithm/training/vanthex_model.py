"""Integrated VANTHEX Base model facade.

This module composes the repository's canonical architecture profile,
student-owned tokenizer, Safetensors checkpoint loader, PyTorch Transformer,
causal KV-cache inference, and next-token training step. It deliberately does
not introduce a second parameter layout or silently substitute BGE weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base_model import (
    BASE_DIMENSIONS,
    BASE_INITIALIZATION_SEED,
    BASE_MODEL_NAME,
    BASE_MODEL_VERSION,
)
from .model_profile import SequenceModelDimensions
from .student_tokenizer import StudentBPETokenizer
from .tokenizer import ByteTokenizer
from .tokenizer_protocol import TokenizerProtocol
from .torch_inference import new_torch_kv_cache, torch_forward_cached
from .torch_weight_backend import (
    build_torch_sequence_foundation,
    load_torch_safetensors_checkpoint,
    train_torch_sequence_step,
)
from .weight_init import generate_safetensors_model_weights


@dataclass(frozen=True)
class VanthexModelConfig:
    """Runtime paths and device for the repository's canonical Base model."""

    checkpoint_dir: str | Path
    tokenizer_dir: str | Path
    device: str = "cpu"
    dimensions: SequenceModelDimensions = BASE_DIMENSIONS

    def __post_init__(self) -> None:
        if not isinstance(self.dimensions, SequenceModelDimensions):
            raise TypeError("dimensions must be SequenceModelDimensions")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a non-empty torch device string")


class VanthexModel:
    """A single integrated model instance for training and text generation."""

    def __init__(self, config: VanthexModelConfig, model: Any, tokenizer: TokenizerProtocol):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        if tokenizer.vocabulary_size != config.dimensions.vocabulary_size:
            raise ValueError(
                "tokenizer vocabulary does not match model vocabulary: "
                f"{tokenizer.vocabulary_size} != {config.dimensions.vocabulary_size}"
            )

    @classmethod
    def initialize_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        *,
        dimensions: SequenceModelDimensions = BASE_DIMENSIONS,
        seed: int = BASE_INITIALIZATION_SEED,
        max_shard_bytes: int = 190_000_000,
    ) -> dict[str, object]:
        """Create and validate random initialization weights; this is not pretraining."""
        return generate_safetensors_model_weights(
            checkpoint_dir,
            dimensions,
            seed=seed,
            max_shard_bytes=max_shard_bytes,
        )

    @classmethod
    def load(
        cls,
        config: VanthexModelConfig,
        *,
        trainable: bool = False,
    ) -> "VanthexModel":
        """Load only a checksum-validated tokenizer and canonical model checkpoint."""
        tokenizer_root = Path(config.tokenizer_dir)
        if (tokenizer_root / "tokenizer_manifest.json").is_file():
            tokenizer = StudentBPETokenizer.load(tokenizer_root)
        else:
            tokenizer = ByteTokenizer.load(tokenizer_root / "tokenizer.json")
        if tokenizer.vocabulary_size != config.dimensions.vocabulary_size:
            raise ValueError(
                "tokenizer vocabulary does not match configured model vocabulary"
            )
        weights = load_torch_safetensors_checkpoint(
            str(config.checkpoint_dir),
            config.dimensions,
            device=config.device,
        )
        model = build_torch_sequence_foundation(
            weights, config.dimensions, trainable=trainable
        )
        return cls(config, model, tokenizer)

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> str:
        """Generate text with request-local KV caching and bounded context.

        Lightweight generator adapters are supported for integration tests and
        host-provided inference engines. Native VANTHEX Torch models use the
        validated KV-cache path below.
        """
        if not hasattr(self.model, "parameters") and callable(getattr(self.model, "generate", None)):
            return self.model.generate(prompt, max_new_tokens=max_new_tokens)
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("VANTHEX inference requires the optional torch extra") from exc
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not isinstance(top_p, (int, float)) or isinstance(top_p, bool) or not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

        token_ids = self.tokenizer.encode(prompt)
        if not token_ids:
            raise ValueError("tokenizer returned an empty prompt")
        if len(token_ids) > self.config.dimensions.max_sequence_length:
            raise ValueError("prompt exceeds the model context capacity")

        cache = new_torch_kv_cache(self.model)
        generated: list[int] = []
        eos_id = self.tokenizer.eos_id
        self.model.eval()
        with torch.inference_mode():
            logits = None
            for token_id in token_ids:
                logits = torch_forward_cached(self.model, token_id, cache)
            for _ in range(max_new_tokens):
                scores = logits.float()
                generation_vocab_size = getattr(
                    self.tokenizer, "generation_vocabulary_size", self.tokenizer.vocabulary_size
                )
                if generation_vocab_size < scores.numel():
                    scores[generation_vocab_size:] = float("-inf")
                if temperature > 0:
                    scores = scores / float(temperature)
                    sorted_scores, sorted_indices = torch.sort(scores, descending=True)
                    probabilities = torch.softmax(sorted_scores, dim=-1)
                    cumulative = torch.cumsum(probabilities, dim=-1)
                    remove = cumulative - probabilities >= float(top_p)
                    sorted_scores[remove] = float("-inf")
                    filtered = torch.full_like(scores, float("-inf"))
                    filtered.scatter_(0, sorted_indices, sorted_scores)
                    probabilities = torch.softmax(filtered, dim=-1)
                    next_id = int(torch.multinomial(probabilities, 1).item())
                else:
                    next_id = int(torch.argmax(scores).item())
                generated.append(next_id)
                if next_id == eos_id:
                    break
                if cache.sequence_length >= self.config.dimensions.max_sequence_length:
                    break
                logits = torch_forward_cached(self.model, next_id, cache)
        return self.tokenizer.decode(generated)

    def train_step(
        self,
        input_ids,
        target_ids,
        optimizer,
        *,
        max_grad_norm: float | None = 1.0,
        scheduler=None,
    ) -> dict[str, float | int]:
        """Run the repository's validated next-token optimizer step."""
        return train_torch_sequence_step(
            self.model,
            input_ids,
            target_ids,
            optimizer,
            max_grad_norm=max_grad_norm,
            scheduler=scheduler,
        )

    def architecture_report(self) -> dict[str, object]:
        dimensions = self.config.dimensions
        return {
            "name": BASE_MODEL_NAME,
            "version": BASE_MODEL_VERSION,
            "architecture": "causal-transformer",
            "dimensions": {
                "vocabulary_size": dimensions.vocabulary_size,
                "model_width": dimensions.model_width,
                "max_sequence_length": dimensions.max_sequence_length,
                "num_layers": dimensions.num_layers,
                "num_heads": dimensions.num_heads,
                "feedforward_width": dimensions.feedforward_width,
            },
            "tokenizer_vocabulary_size": self.tokenizer.vocabulary_size,
            "device": str(next(self.model.parameters()).device),
            "checkpoint_dir": str(self.config.checkpoint_dir),
            "tokenizer_dir": str(self.config.tokenizer_dir),
            "weights_status": "loaded",
            "training_status": "trainable" if any(
                parameter.requires_grad for parameter in self.model.parameters()
            ) else "inference",
        }
