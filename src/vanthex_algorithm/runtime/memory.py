"""Persistent, local-first memory for VANTHEX.

Memory is application state, not model-weight learning. Callers decide what is
safe and useful to store; retrieval returns evidence with provenance metadata.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


_WORD_RE = re.compile(r"[\\w]{2,}", re.UNICODE)


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    namespace: str
    content: str
    kind: str
    created_at: float
    updated_at: float
    importance: float
    tags: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class MemoryHit:
    record: MemoryRecord
    score: float


class MemoryStore:
    """SQLite-backed memory store with namespace isolation and lexical retrieval."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    content TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    importance REAL NOT NULL,
                    tags_json TEXT NOT NULL,
                    source TEXT NOT NULL
                )
            """)
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_namespace_time "
                "ON memories(namespace, updated_at DESC)"
            )

    @staticmethod
    def _record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            memory_id=row["memory_id"],
            namespace=row["namespace"],
            content=row["content"],
            kind=row["kind"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            importance=row["importance"],
            tags=tuple(json.loads(row["tags_json"])),
            source=row["source"],
        )

    def put(
        self,
        content: str,
        *,
        namespace: str = "default",
        kind: str = "note",
        importance: float = 0.5,
        tags: Iterable[str] = (),
        source: str = "user_or_application",
        memory_id: str | None = None,
    ) -> MemoryRecord:
        text = content.strip()
        if not text:
            raise ValueError("memory content must not be empty")
        if not namespace.strip():
            raise ValueError("namespace must not be empty")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be between 0 and 1")
        now = time.time()
        key = memory_id or str(uuid.uuid4())
        clean_tags = tuple(dict.fromkeys(str(t).strip() for t in tags if str(t).strip()))
        with self._connect() as db:
            db.execute(
                """INSERT INTO memories
                   (memory_id, namespace, content, kind, created_at, updated_at,
                    importance, tags_json, source)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(memory_id) DO UPDATE SET
                     namespace=excluded.namespace, content=excluded.content,
                     kind=excluded.kind, updated_at=excluded.updated_at,
                     importance=excluded.importance, tags_json=excluded.tags_json,
                     source=excluded.source""",
                (key, namespace, text, kind, now, now, importance,
                 json.dumps(clean_tags, ensure_ascii=False), source),
            )
            row = db.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (key,)
            ).fetchone()
        return self._record(row)

    def get(self, memory_id: str, *, namespace: str = "default") -> MemoryRecord | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM memories WHERE memory_id=? AND namespace=?",
                (memory_id, namespace),
            ).fetchone()
        return self._record(row) if row else None

    def search(
        self,
        query: str,
        *,
        namespace: str = "default",
        limit: int = 8,
        min_score: float = 0.0,
    ) -> list[MemoryHit]:
        if limit < 1:
            raise ValueError("limit must be positive")
        terms = set(_WORD_RE.findall(query.casefold()))
        if not terms:
            return []
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM memories WHERE namespace=?",
                (namespace,),
            ).fetchall()
        hits: list[MemoryHit] = []
        for row in rows:
            record = self._record(row)
            haystack = (record.content + " " + " ".join(record.tags)).casefold()
            words = set(_WORD_RE.findall(haystack))
            overlap = len(terms & words) / max(1, len(terms))
            phrase_bonus = 0.2 if query.casefold().strip() in haystack else 0.0
            recency_days = max(0.0, (time.time() - record.updated_at) / 86400.0)
            recency = 0.05 / (1.0 + recency_days / 30.0)
            score = min(1.0, overlap * 0.75 + phrase_bonus + recency + record.importance * 0.1)
            if overlap > 0 and score >= min_score:
                hits.append(MemoryHit(record=record, score=score))
        hits.sort(key=lambda hit: (hit.score, hit.record.updated_at), reverse=True)
        return hits[:limit]

    def list_recent(self, *, namespace: str = "default", limit: int = 20) -> list[MemoryRecord]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM memories WHERE namespace=? "
                "ORDER BY updated_at DESC LIMIT ?",
                (namespace, limit),
            ).fetchall()
        return [self._record(row) for row in rows]

    def delete(self, memory_id: str, *, namespace: str = "default") -> bool:
        with self._connect() as db:
            cursor = db.execute(
                "DELETE FROM memories WHERE memory_id=? AND namespace=?",
                (memory_id, namespace),
            )
            return cursor.rowcount > 0

    def count(self, *, namespace: str = "default") -> int:
        with self._connect() as db:
            row = db.execute(
                "SELECT COUNT(*) AS n FROM memories WHERE namespace=?", (namespace,)
            ).fetchone()
        return int(row["n"])

    def export_json(self, *, namespace: str = "default") -> list[dict[str, object]]:
        return [asdict(item) for item in self.list_recent(namespace=namespace, limit=100000)]
