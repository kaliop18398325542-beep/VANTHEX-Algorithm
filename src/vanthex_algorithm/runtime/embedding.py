"""Optional GGUF text-embedding backend for VANTHEX."""
from __future__ import annotations

import math
from threading import Lock
from typing import Sequence


class GGUFTextEmbedder:
    """Loads an embedding-capable GGUF through llama-cpp-python.

    This is an encoder interface, not a text-generation model interface.
    The GGUF file must be supplied locally by the deployment environment.
    """

    def __init__(self, model_path: str, *, n_ctx: int = 512, n_threads: int | None = None):
        if n_ctx < 8:
            raise ValueError("n_ctx must be at least 8")
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "GGUF embedding requires llama-cpp-python; install a build compatible "
                "with the target CPU/GPU and GGUF architecture"
            ) from exc
        kwargs = {"model_path": model_path, "embedding": True, "n_ctx": n_ctx, "verbose": False}
        if n_threads is not None:
            kwargs["n_threads"] = n_threads
        self._model = Llama(**kwargs)
        self._lock = Lock()

    @staticmethod
    def _normalize(vector: Sequence[float]) -> list[float]:
        values = [float(x) for x in vector]
        norm = math.sqrt(sum(x * x for x in values))
        if not values or norm == 0.0:
            raise ValueError("embedding backend returned an empty or zero vector")
        return [x / norm for x in values]

    def embed(self, texts: str | Sequence[str]) -> list[list[float]]:
        inputs = [texts] if isinstance(texts, str) else list(texts)
        if not inputs or any(not isinstance(text, str) or not text.strip() for text in inputs):
            raise ValueError("texts must contain non-empty strings")
        with self._lock:
            response = self._model.create_embedding(input=inputs)
        try:
            rows = response["data"]
            vectors = [row["embedding"] for row in rows]
        except (KeyError, TypeError) as exc:
            raise RuntimeError("unexpected llama.cpp embedding response schema") from exc
        if len(vectors) != len(inputs):
            raise RuntimeError("embedding backend returned a different number of vectors")
        normalized = [self._normalize(vector) for vector in vectors]
        dims = {len(vector) for vector in normalized}
        if len(dims) != 1:
            raise RuntimeError("embedding backend returned inconsistent vector dimensions")
        return normalized

    @property
    def dimension(self) -> int:
        return len(self.embed("dimension probe")[0])
