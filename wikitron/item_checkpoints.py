"""Persistent per-text-unit checkpoints for GraphRAG extraction."""

from __future__ import annotations

import atexit
import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

_ENTITY_COLUMNS = ["title", "type", "description", "source_id"]
_RELATIONSHIP_COLUMNS = ["source", "target", "description", "source_id", "weight"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _frame(records: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(records, columns=columns)


class ItemCheckpointStore:
    """Store extraction results by text-unit ID in a signature-scoped SQLite file."""

    def __init__(self, path: str | Path, signature: str):
        self.path = Path(path)
        self.signature = signature
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection: sqlite3.Connection | None = sqlite3.connect(
            self.path, timeout=30, check_same_thread=False
        )
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=NORMAL")
        with self._lock, self._connection:
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)"
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS items (
                    source_id TEXT PRIMARY KEY,
                    entities TEXT NOT NULL,
                    relationships TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            row = self._connection.execute(
                "SELECT value FROM metadata WHERE key = 'signature'"
            ).fetchone()
            if row is None or row[0] != signature:
                self._connection.execute("DELETE FROM items")
                self._connection.execute(
                    "INSERT OR REPLACE INTO metadata(key, value) VALUES ('signature', ?)",
                    (signature,),
                )
            self._count = self._connection.execute(
                "SELECT COUNT(*) FROM items"
            ).fetchone()[0]
        atexit.register(self.close)

    def __enter__(self) -> "ItemCheckpointStore":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def load(self, source_id: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        with self._lock:
            if self._connection is None:
                return None
            row = self._connection.execute(
                "SELECT entities, relationships FROM items WHERE source_id = ?",
                (source_id,),
            ).fetchone()
        if row is None:
            return None
        return (
            _frame(json.loads(row[0]), _ENTITY_COLUMNS),
            _frame(json.loads(row[1]), _RELATIONSHIP_COLUMNS),
        )

    def save(
        self,
        source_id: str,
        entities: pd.DataFrame,
        relationships: pd.DataFrame,
    ) -> None:
        entity_json = json.dumps(
            entities.to_dict(orient="records"), ensure_ascii=False, default=str
        )
        relationship_json = json.dumps(
            relationships.to_dict(orient="records"), ensure_ascii=False, default=str
        )
        updated_at = _now()
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                INSERT OR IGNORE INTO items(source_id, entities, relationships, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (source_id, entity_json, relationship_json, updated_at),
            )
            if cursor.rowcount:
                self._count += 1
            else:
                self._connection.execute(
                    """
                    UPDATE items
                    SET entities = ?, relationships = ?, updated_at = ?
                    WHERE source_id = ?
                    """,
                    (entity_json, relationship_json, updated_at, source_id),
                )

    def count(self) -> int:
        with self._lock:
            return self._count


_CURRENT_STORE: ContextVar[ItemCheckpointStore | None] = ContextVar(
    "wikitron_item_checkpoint_store", default=None
)


def current_item_checkpoint_store() -> ItemCheckpointStore | None:
    return _CURRENT_STORE.get()


@contextmanager
def item_checkpoint_context(store: ItemCheckpointStore):
    token = _CURRENT_STORE.set(store)
    try:
        yield
    finally:
        _CURRENT_STORE.reset(token)


def install_item_checkpoint_compat() -> None:
    """Reuse saved extraction results without changing GraphRAG's public API."""

    from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor

    original = GraphExtractor.__call__
    if getattr(original, "_wikitron_item_checkpoint", False):
        return

    async def wrapped(self: Any, text: str, entity_types: list[str], source_id: str):
        store = _CURRENT_STORE.get()
        if store is None:
            return await original(self, text, entity_types, source_id)
        key = (
            str(source_id)
            if source_id is not None
            else hashlib.sha256(text.encode("utf-8")).hexdigest()
        )
        cached = store.load(key)
        if cached is not None:
            return cached

        errors: list[tuple[Any, ...]] = []
        original_on_error = self._on_error

        def on_error(*args: Any) -> None:
            errors.append(args)
            original_on_error(*args)

        self._on_error = on_error
        try:
            result = await original(self, text, entity_types, source_id)
        finally:
            self._on_error = original_on_error
        if not errors:
            store.save(key, *result)
        return result

    wrapped._wikitron_item_checkpoint = True
    GraphExtractor.__call__ = wrapped
