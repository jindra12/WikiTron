"""Wall-clock and token-throughput measurements for training runs."""

from __future__ import annotations

import math
import sqlite3
import statistics
import time
from typing import Any, Mapping, Sequence

_SPEED_COLUMNS = {
    "main_training_results": {
        "baseline_duration_seconds": "REAL",
        "baseline_completion_tokens": "INTEGER",
        "candidate_duration_seconds": "REAL",
        "candidate_completion_tokens": "INTEGER",
        "candidate_retrieval_seconds": "REAL",
    },
    "capability_results": {
        "baseline_duration_seconds": "REAL",
        "baseline_completion_tokens": "INTEGER",
        "candidate_duration_seconds": "REAL",
        "candidate_completion_tokens": "INTEGER",
        "candidate_retrieval_seconds": "REAL",
    },
}


def ensure_speed_columns(connection: sqlite3.Connection, table: str) -> None:
    """Add timing columns to databases created by older WikiTron versions."""

    columns = _SPEED_COLUMNS[table]
    existing = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
    for name, declaration in columns.items():
        if name not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def complete_with_speed(
    client: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    prefix: str,
    **kwargs: Any,
) -> tuple[str, dict[str, Any]]:
    """Complete one request and return flat timing fields for a results table."""

    started = time.perf_counter()
    answer = client.complete(messages, **kwargs)
    duration = time.perf_counter() - started
    token_client = getattr(client, "client", client)
    tokens = getattr(token_client, "last_completion_tokens", None)
    token_count = _number(tokens)
    retrieval = getattr(client, "last_retrieval_duration_seconds", None)
    return answer, {
        f"{prefix}_duration_seconds": duration,
        f"{prefix}_completion_tokens": int(token_count) if token_count is not None else None,
        f"{prefix}_retrieval_seconds": _number(retrieval),
    }


def summarize_speed(rows: Sequence[Mapping[str, Any]], prefix: str) -> dict[str, Any]:
    """Aggregate per-prompt measurements without inventing missing token usage."""

    durations: list[float] = []
    token_pairs: list[tuple[float, float]] = []
    retrieval: list[float] = []
    for row in rows:
        duration = _number(row.get(f"{prefix}_duration_seconds"))
        if duration is not None:
            durations.append(duration)
            tokens = _number(row.get(f"{prefix}_completion_tokens"))
            if tokens is not None:
                token_pairs.append((duration, tokens))
        retrieval_seconds = _number(row.get(f"{prefix}_retrieval_seconds"))
        if retrieval_seconds is not None:
            retrieval.append(retrieval_seconds)
    if not durations:
        return {"status": "not_measured"}
    result: dict[str, Any] = {
        "status": "measured",
        "prompts": len(durations),
        "total_seconds": sum(durations),
        "mean_seconds_per_prompt": statistics.fmean(durations),
        "median_seconds_per_prompt": statistics.median(durations),
    }
    if token_pairs:
        token_seconds = sum(duration for duration, _ in token_pairs)
        token_count = sum(tokens for _, tokens in token_pairs)
        result["token_prompts"] = len(token_pairs)
        result["completion_tokens"] = int(token_count)
        if token_seconds > 0:
            result["tokens_per_second"] = token_count / token_seconds
    if retrieval:
        result["retrieval"] = {
            "prompts": len(retrieval),
            "total_seconds": sum(retrieval),
            "mean_seconds_per_prompt": statistics.fmean(retrieval),
        }
    return result


def collect_speed(
    results: Sequence[Mapping[str, Any]],
    regression_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the three published phases: baseline, AGENTS/RAG, and LoRA."""

    return {
        "method": (
            "Wall-clock seconds around each model completion. Tokens/second uses "
            "API completion_tokens when available; RAG phases include retrieval time."
        ),
        "baseline": summarize_speed(results, "baseline"),
        "agents_rag": summarize_speed(results, "candidate"),
        "lora": summarize_speed(regression_results, "candidate"),
    }
