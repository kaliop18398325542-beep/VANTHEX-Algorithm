"""Semantic retrieval over VANTHEX persistent memories."""
from __future__ import annotations

from typing import Protocol, Sequence

from .memory import MemoryHit, MemoryStore


class TextEmbedder(Protocol):
    def embed(self, texts: str | Sequence[str]) -> list[list[float]]: ...


class SemanticMemoryRetriever:
    """Ranks stored memories by cosine similarity using a pluggable encoder.

    Embeddings are cached in process and refreshed when a record changes.
    For large memory collections, replace this cache with a persistent vector index.
    """

    def __init__(self, memory: MemoryStore, encoder: TextEmbedder, *, namespace: str = "default"):
        self.memory = memory
        self.encoder = encoder
        self.namespace = namespace
        self._cache: dict[str, tuple[float, list[float]]] = {}

    def search(self, query: str, *, limit: int = 8, min_score: float = 0.0) -> list[MemoryHit]:
        if not query.strip():
            return []
        if limit < 1:
            raise ValueError("limit must be positive")
        records = self.memory.list_recent(namespace=self.namespace, limit=100000)
        active_ids = {record.memory_id for record in records}
        self._cache = {key: value for key, value in self._cache.items() if key in active_ids}
        missing = [record for record in records
                   if record.memory_id not in self._cache
                   or self._cache[record.memory_id][0] != record.updated_at]
        for start in range(0, len(missing), 32):
            batch = missing[start:start + 32]
            texts = [record.content for record in batch]
            vectors = self.encoder.embed(texts)
            if len(vectors) != len(batch):
                raise RuntimeError("encoder returned an invalid batch size")
            for record, vector in zip(batch, vectors):
                self._cache[record.memory_id] = (record.updated_at, vector)

        query_vector = self.encoder.embed(query)[0]
        hits: list[MemoryHit] = []
        for record in records:
            vector = self._cache[record.memory_id][1]
            if len(vector) != len(query_vector):
                raise RuntimeError("query and memory embedding dimensions do not match")
            score = sum(a * b for a, b in zip(query_vector, vector))
            if score >= min_score:
                hits.append(MemoryHit(record=record, score=float(score)))
        hits.sort(key=lambda hit: (hit.score, hit.record.updated_at), reverse=True)
        return hits[:limit]
