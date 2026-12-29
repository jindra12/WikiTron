"""Validator-generated capability regression tests with local SQLite results."""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from .clients import ChatClient
from .config import CapabilityConfig
from .pipeline import extract_json_object

GENERATION_MAX_TOKENS = 8192
VALIDATION_MAX_TOKENS = 512


def build_generation_prompt(
    capabilities: str,
    count: int,
    *,
    offset: int = 0,
    previous_prompts: Sequence[str] = (),
) -> str:
    """Ask the validator for a batch of capability prompts and reference answers."""

    if not capabilities.strip() or count <= 0 or offset < 0:
        raise ValueError("capabilities, a positive count, and a non-negative offset are required")
    return (
        f"Create exactly {count} diverse examples {offset + 1} through {offset + count} "
        "for a capability regression suite. The validator must look for the abilities "
        f"the tested model is supposed to have: {capabilities.strip()}. "
        "Each example needs a self-contained user prompt, a correct reference answer, "
        "and the ability it exercises. Do not repeat previous prompts.\n"
        "Return only a JSON object with an 'examples' list of exactly the requested "
        "number of objects. Each object must have non-empty string fields 'prompt', "
        "'answer', and 'ability'.\n"
        "Previous prompts: "
        + json.dumps(list(previous_prompts), ensure_ascii=False)
    )


def parse_generated_examples(text: str, expected_count: int) -> list[dict[str, str]]:
    """Validate the validator's prompt/reference-answer JSON batch."""

    value = extract_json_object(text)
    raw_examples = value.get("examples")
    if not isinstance(raw_examples, list) or len(raw_examples) != expected_count:
        raise ValueError(f"validator must return exactly {expected_count} examples")
    examples: list[dict[str, str]] = []
    for item in raw_examples:
        if not isinstance(item, Mapping):
            raise ValueError("each generated example must be an object")
        example = {}
        for key in ("prompt", "answer", "ability"):
            field = item.get(key)
            if not isinstance(field, str) or not field.strip():
                raise ValueError(f"generated example field {key} must be a non-empty string")
            example[key] = field
        examples.append(example)
    return examples


def generate_examples(client: ChatClient, config: CapabilityConfig) -> list[dict[str, str]]:
    """Generate the complete suite in bounded validator batches."""

    config.validate()
    examples: list[dict[str, str]] = []
    seen: set[str] = set()
    for offset in range(0, config.count, config.batch_size):
        count = min(config.batch_size, config.count - offset)
        previous = [example["prompt"] for example in examples]
        response = client.complete(
            [
                {
                    "role": "user",
                    "content": build_generation_prompt(
                        config.capabilities,
                        count,
                        offset=offset,
                        previous_prompts=previous,
                    ),
                }
            ],
            max_tokens=GENERATION_MAX_TOKENS,
        )
        batch = parse_generated_examples(response, count)
        for example in batch:
            if example["prompt"] in seen:
                raise ValueError(f"validator generated duplicate prompt: {example['prompt']!r}")
            seen.add(example["prompt"])
        examples.extend(batch)
    return examples


def build_rating_prompt(
    example: Mapping[str, str],
    baseline_answer: str,
    candidate_answer: str,
) -> str:
    """Ask the validator to rate both answers on the same 0–100 scale."""

    payload = {
        "ability": example["ability"],
        "prompt": example["prompt"],
        "reference_answer": example["answer"],
        "baseline_answer": baseline_answer,
        "candidate_answer": candidate_answer,
    }
    return (
        "You are validating a capability regression test. Use the google_search tool "
        "to verify factual claims when the tool is available. Look specifically for the "
        "stated ability in both answers. Compare them with the reference answer, "
        "allowing equivalent correct answers. Rate each answer from 0 to 100, where "
        "100 is excellent and 0 is unusable. Return only a JSON object with 'baseline' "
        "and 'candidate' objects. Each object must contain numeric 'rating' and string "
        "'reason' fields.\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def _rating(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"rating field {field} must be numeric")
    rating = float(value)
    if not math.isfinite(rating) or not 0 <= rating <= 100:
        raise ValueError(f"rating field {field} must be between 0 and 100")
    return rating


def parse_rating_verdict(text: str) -> dict[str, dict[str, Any]]:
    """Validate the validator's paired 0–100 ratings."""

    value = extract_json_object(text)
    ratings: dict[str, dict[str, Any]] = {}
    for name in ("baseline", "candidate"):
        item = value.get(name)
        if not isinstance(item, Mapping):
            raise ValueError(f"rating verdict must contain a {name} object")
        reason = item.get("reason", "")
        if not isinstance(reason, str):
            raise ValueError(f"rating verdict field {name}.reason must be a string")
        ratings[name] = {"rating": _rating(item.get("rating"), name), "reason": reason}
    return ratings


def rate_answers(
    client: ChatClient,
    example: Mapping[str, str],
    baseline_answer: str,
    candidate_answer: str,
) -> dict[str, dict[str, Any]]:
    """Rate both model answers with one validator request."""

    response = client.complete(
        [
            {
                "role": "user",
                "content": build_rating_prompt(example, baseline_answer, candidate_answer),
            }
        ],
        max_tokens=VALIDATION_MAX_TOKENS,
        temperature=0.0,
    )
    return parse_rating_verdict(response)


def rating_statistics(ratings: Sequence[float]) -> dict[str, float]:
    """Return mean and population standard deviation for a fixed test suite."""

    if not ratings:
        raise ValueError("at least one rating is required")
    return {
        "mean": statistics.fmean(ratings),
        "std_dev": statistics.pstdev(ratings) if len(ratings) > 1 else 0.0,
    }


def resolve_database_path(path: str | Path) -> Path:
    """Resolve relative database paths from the WikiTron repository root."""

    database = Path(path)
    if database.is_absolute():
        return database
    return Path(__file__).resolve().parent.parent / database


def _toml_value(value: object) -> str:
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _toml_header(line: str) -> str | None:
    stripped = line.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        return stripped[1:-1].strip()
    return None


def _config_block(name: str, values: Mapping[str, object]) -> list[str]:
    return [f"[{name}]"] + [f"{key} = {_toml_value(value)}" for key, value in values.items()]


def update_capability_config(path: str | Path, config: CapabilityConfig) -> bool:
    """Replace capability TOML sections while preserving all other settings."""

    config.validate()
    path = Path(path)
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = original.splitlines()
    targets = {"capabilities", "capabilities.baseline", "capabilities.candidate"}
    ranges = []
    for index, line in enumerate(lines):
        if _toml_header(line) not in targets:
            continue
        end = next(
            (
                next_index
                for next_index in range(index + 1, len(lines))
                if _toml_header(lines[next_index]) is not None
            ),
            len(lines),
        )
        ranges.append((index, end))
    for start, end in sorted(ranges, reverse=True):
        del lines[start:end]
    while lines and not lines[-1].strip():
        lines.pop()
    blocks = [
        _config_block(
            "capabilities",
            {
                "count": config.count,
                "database": config.database,
                "capabilities": config.capabilities,
                "batch_size": config.batch_size,
            },
        )
    ]
    for name, client in (("capabilities.baseline", config.baseline), ("capabilities.candidate", config.candidate)):
        if client is not None:
            blocks.append(
                _config_block(
                    name,
                    {
                        "url": client.url,
                        "model": client.model,
                        "api_key_env": client.api_key_env,
                        "reasoning_effort": client.reasoning_effort,
                        "max_tokens": client.max_tokens,
                        "temperature": client.temperature,
                        "timeout_seconds": client.timeout_seconds,
                    },
                )
            )
    if lines:
        lines.append("")
    for block in blocks:
        lines.extend(block)
        lines.append("")
    updated = "\n".join(lines).rstrip() + "\n"
    if updated == original:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(updated, encoding="utf-8")
    return True


class CapabilityStore:
    """Small SQLite store for run metadata and per-prompt ratings."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.connection: sqlite3.Connection | None = None

    def __enter__(self) -> "CapabilityStore":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS capability_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                capabilities TEXT NOT NULL,
                baseline_model TEXT NOT NULL,
                candidate_model TEXT NOT NULL,
                validator_model TEXT NOT NULL,
                status TEXT NOT NULL,
                total INTEGER NOT NULL,
                passed INTEGER NOT NULL DEFAULT 0,
                baseline_mean REAL,
                baseline_std_dev REAL,
                candidate_mean REAL,
                candidate_std_dev REAL,
                threshold REAL
            );
            CREATE TABLE IF NOT EXISTS capability_results (
                run_id INTEGER NOT NULL,
                prompt_index INTEGER NOT NULL,
                ability TEXT NOT NULL,
                prompt TEXT NOT NULL,
                reference_answer TEXT NOT NULL,
                baseline_answer TEXT NOT NULL,
                baseline_rating REAL NOT NULL,
                baseline_reason TEXT NOT NULL,
                candidate_answer TEXT NOT NULL,
                candidate_rating REAL NOT NULL,
                candidate_reason TEXT NOT NULL,
                verdict_json TEXT NOT NULL,
                PRIMARY KEY (run_id, prompt_index),
                FOREIGN KEY (run_id) REFERENCES capability_runs(id)
            );
            """
        )
        self.connection.commit()
        return self

    def __exit__(self, *args: object) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def start_run(
        self,
        *,
        capabilities: str,
        baseline_model: str,
        candidate_model: str,
        validator_model: str,
        total: int,
    ) -> int:
        assert self.connection is not None
        cursor = self.connection.execute(
            """
            INSERT INTO capability_runs
                (capabilities, baseline_model, candidate_model, validator_model, status, total)
            VALUES (?, ?, ?, ?, 'running', ?)
            """,
            (capabilities, baseline_model, candidate_model, validator_model, total),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def add_result(
        self,
        run_id: int,
        index: int,
        example: Mapping[str, str],
        baseline_answer: str,
        candidate_answer: str,
        verdict: Mapping[str, Any],
    ) -> None:
        assert self.connection is not None
        baseline = verdict["baseline"]
        candidate = verdict["candidate"]
        self.connection.execute(
            """
            INSERT INTO capability_results
                (run_id, prompt_index, ability, prompt, reference_answer,
                 baseline_answer, baseline_rating, baseline_reason,
                 candidate_answer, candidate_rating, candidate_reason, verdict_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                index,
                example["ability"],
                example["prompt"],
                example["answer"],
                baseline_answer,
                baseline["rating"],
                baseline["reason"],
                candidate_answer,
                candidate["rating"],
                candidate["reason"],
                json.dumps(verdict, ensure_ascii=False),
            ),
        )
        self.connection.commit()

    def finish_run(
        self,
        run_id: int,
        status: str,
        passed: bool,
        baseline: Mapping[str, float] | None = None,
        candidate: Mapping[str, float] | None = None,
        threshold: float | None = None,
    ) -> None:
        assert self.connection is not None
        self.connection.execute(
            """
            UPDATE capability_runs SET status = ?, passed = ?,
                baseline_mean = ?, baseline_std_dev = ?,
                candidate_mean = ?, candidate_std_dev = ?, threshold = ?
            WHERE id = ?
            """,
            (
                status,
                int(passed),
                baseline["mean"] if baseline else None,
                baseline["std_dev"] if baseline else None,
                candidate["mean"] if candidate else None,
                candidate["std_dev"] if candidate else None,
                threshold,
                run_id,
            ),
        )
        self.connection.commit()


def _model_name(client: ChatClient) -> str:
    config = getattr(client, "config", None)
    return getattr(config, "model", "unknown")


def run_capability_workflow(
    baseline_client: ChatClient,
    candidate_client: ChatClient,
    validator_client: ChatClient,
    config: CapabilityConfig,
    database_path: str | Path | None = None,
    regression_std_dev: float = 2.0,
) -> dict[str, Any]:
    """Generate, rate, compare, and persist a capability regression run."""

    config.validate()
    if regression_std_dev < 0:
        raise ValueError("regression standard-deviation gate cannot be negative")
    examples = generate_examples(validator_client, config)
    database = resolve_database_path(database_path or config.database)
    results: list[dict[str, Any]] = []
    baseline_ratings: list[float] = []
    candidate_ratings: list[float] = []
    with CapabilityStore(database) as store:
        run_id = store.start_run(
            capabilities=config.capabilities,
            baseline_model=_model_name(baseline_client),
            candidate_model=_model_name(candidate_client),
            validator_model=_model_name(validator_client),
            total=config.count,
        )
        try:
            for index, example in enumerate(examples):
                answers = []
                for client in (baseline_client, candidate_client):
                    answer = client.complete([{"role": "user", "content": example["prompt"]}])
                    if not answer.strip():
                        raise ValueError(f"{_model_name(client)} returned an empty answer")
                    answers.append(answer)
                baseline_answer, candidate_answer = answers
                verdict = rate_answers(
                    validator_client, example, baseline_answer, candidate_answer
                )
                baseline_rating = verdict["baseline"]["rating"]
                candidate_rating = verdict["candidate"]["rating"]
                baseline_ratings.append(baseline_rating)
                candidate_ratings.append(candidate_rating)
                result = {
                    "prompt_index": index,
                    **example,
                    "baseline_answer": baseline_answer,
                    "candidate_answer": candidate_answer,
                    "baseline_rating": baseline_rating,
                    "candidate_rating": candidate_rating,
                    "baseline_reason": verdict["baseline"]["reason"],
                    "candidate_reason": verdict["candidate"]["reason"],
                }
                store.add_result(
                    run_id, index, example, baseline_answer, candidate_answer, verdict
                )
                results.append(result)
            baseline_stats = rating_statistics(baseline_ratings)
            candidate_stats = rating_statistics(candidate_ratings)
            threshold = baseline_stats["mean"] - regression_std_dev * baseline_stats["std_dev"]
            passed = candidate_stats["mean"] >= threshold
            store.finish_run(
                run_id, "completed", passed, baseline_stats, candidate_stats, threshold
            )
        except Exception:
            store.finish_run(run_id, "failed", False)
            raise
    return {
        "run_id": run_id,
        "results": results,
        "database": str(database),
        "baseline": baseline_stats,
        "candidate": candidate_stats,
        "threshold": threshold,
        "passed": passed,
        "total": len(results),
    }
