"""Validator-generated capability regression tests with local SQLite results."""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .clients import ChatClient, complete_batch, validator_messages
from .config import CapabilityConfig
from .pipeline import extract_json_object
from .speed import complete_with_speed, ensure_speed_columns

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


def generate_examples(
    client: ChatClient,
    config: CapabilityConfig,
    previous_prompts: Sequence[str] = (),
    *,
    progress_callback: Callable[[str, str, Mapping[str, Any] | None], None] | None = None,
    progress_offset: int = 0,
    progress_total: int | None = None,
) -> list[dict[str, str]]:
    """Generate the complete suite in bounded validator batches."""

    config.validate()
    examples: list[dict[str, str]] = []
    seen: set[str] = set()
    previous = list(previous_prompts)
    total = progress_total if progress_total is not None else config.count
    if progress_callback is not None:
        progress_callback("regression", "running", {"completed": progress_offset, "total": total})
    for offset in range(0, config.count, config.batch_size):
        count = min(config.batch_size, config.count - offset)
        previous = list(previous_prompts) + [example["prompt"] for example in examples]
        batch = complete_batch(
            client,
            validator_messages(
                build_generation_prompt(
                    config.capabilities,
                    count,
                    offset=offset,
                    previous_prompts=previous,
                )
            ),
            expected_count=count,
            parse_batch=parse_generated_examples,
        )
        for example in batch:
            if example["prompt"] in seen:
                raise ValueError(f"validator generated duplicate prompt: {example['prompt']!r}")
            seen.add(example["prompt"])
        examples.extend(batch)
        if progress_callback is not None:
            progress_callback("regression", "running", {
                "completed": progress_offset + len(examples),
                "total": total,
            })
    if progress_callback is not None:
        progress_callback("regression", "completed", {
            "completed": progress_offset + len(examples),
            "total": total,
        })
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
        "You are validating a capability regression test. Look specifically for the "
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
        validator_messages(build_rating_prompt(example, baseline_answer, candidate_answer)),
        max_tokens=None,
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
        self.connection.row_factory = sqlite3.Row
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
        ensure_speed_columns(self.connection, "capability_results")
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

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        assert self.connection is not None
        row = self.connection.execute(
            "SELECT * FROM capability_runs WHERE id = ?", (run_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def get_results(self, run_id: int) -> list[dict[str, Any]]:
        assert self.connection is not None
        rows = self.connection.execute(
            "SELECT * FROM capability_results WHERE run_id = ? ORDER BY prompt_index",
            (run_id,),
        ).fetchall()
        results = []
        for row in rows:
            results.append({
                "prompt_index": row["prompt_index"],
                "ability": row["ability"],
                "prompt": row["prompt"],
                "answer": row["reference_answer"],
                "baseline_answer": row["baseline_answer"],
                "candidate_answer": row["candidate_answer"],
                "baseline_rating": row["baseline_rating"],
                "candidate_rating": row["candidate_rating"],
                "baseline_reason": row["baseline_reason"],
                "candidate_reason": row["candidate_reason"],
            })
        return results

    def mark_paused(self, run_id: int) -> None:
        assert self.connection is not None
        self.connection.execute(
            "UPDATE capability_runs SET status = 'paused', passed = 0 WHERE id = ?",
            (run_id,),
        )
        self.connection.commit()

    def add_result(
        self,
        run_id: int,
        index: int,
        example: Mapping[str, str],
        baseline_answer: str,
        candidate_answer: str,
        verdict: Mapping[str, Any],
        speed: Mapping[str, Any] | None = None,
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
        if speed is not None:
            self.connection.execute(
                """
                UPDATE capability_results SET baseline_duration_seconds = ?,
                    baseline_completion_tokens = ?, candidate_duration_seconds = ?,
                    candidate_completion_tokens = ?, candidate_retrieval_seconds = ?
                WHERE run_id = ? AND prompt_index = ?
                """,
                (
                    speed.get("baseline_duration_seconds"),
                    speed.get("baseline_completion_tokens"),
                    speed.get("candidate_duration_seconds"),
                    speed.get("candidate_completion_tokens"),
                    speed.get("candidate_retrieval_seconds"),
                    run_id,
                    index,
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
    *,
    resume_run_id: int | None = None,
    deadline: float | None = None,
    stage_callback: Callable[[str, str, Mapping[str, Any] | None], None] | None = None,
) -> dict[str, Any]:
    """Generate, rate, compare, and persist a capability regression run."""

    config.validate()
    if regression_std_dev < 0:
        raise ValueError("regression standard-deviation gate cannot be negative")
    database = resolve_database_path(database_path or config.database)
    run_id = resume_run_id

    def generation_callback(stage: str, status: str, details: Mapping[str, Any] | None = None) -> None:
        if stage_callback is not None:
            stage_callback("regression", status, details)

    try:
        with CapabilityStore(database) as store:
            if run_id is None:
                examples = generate_examples(
                    validator_client, config, progress_callback=generation_callback
                )
                run_id = store.start_run(
                    capabilities=config.capabilities,
                    baseline_model=_model_name(baseline_client),
                    candidate_model=_model_name(candidate_client),
                    validator_model=_model_name(validator_client),
                    total=config.count,
                )
                results: list[dict[str, Any]] = []
            else:
                saved_run = store.get_run(run_id)
                if saved_run is None:
                    raise ValueError(f"capability run not found: {run_id}")
                if saved_run["status"] in {"completed", "failed"}:
                    raise ValueError(f"capability run {run_id} is already finished")
                results = store.get_results(run_id)
                if len(results) < config.count:
                    missing_config = replace(config, count=config.count - len(results))
                    missing = generate_examples(
                        validator_client,
                        missing_config,
                        previous_prompts=[item["prompt"] for item in results],
                        progress_callback=generation_callback,
                        progress_offset=len(results),
                        progress_total=config.count,
                    )
                    examples = [
                        {"ability": item["ability"], "prompt": item["prompt"], "answer": item["answer"]}
                        for item in results
                    ] + missing
                else:
                    examples = [
                        {"ability": item["ability"], "prompt": item["prompt"], "answer": item["answer"]}
                        for item in results
                    ]

            def notify(status: str, details: Mapping[str, Any] | None = None) -> None:
                if stage_callback is not None:
                    stage_callback("regression", status, details)

            def expired() -> bool:
                return deadline is not None and time.time() >= deadline

            def pause() -> dict[str, Any]:
                store.mark_paused(run_id)
                notify("paused", {
                    "reason": "window ended",
                    "run_id": run_id,
                    "completed": len(results),
                    "total": config.count,
                })
                return {
                    "paused": True,
                    "run_id": run_id,
                    "database": str(database),
                    "results": results,
                    "passed": False,
                    "total": len(results),
                }

            notify("running", {"completed": len(results), "total": config.count})
            for index in range(len(results), config.count):
                if expired():
                    return pause()
                example = examples[index]
                answers = []
                speeds = []
                for prefix, client in (("baseline", baseline_client), ("candidate", candidate_client)):
                    answer, speed = complete_with_speed(
                        client,
                        [{"role": "user", "content": example["prompt"]}],
                        prefix=prefix,
                    )
                    if not answer.strip():
                        raise ValueError(f"{_model_name(client)} returned an empty answer")
                    answers.append(answer)
                    speeds.append(speed)
                baseline_answer, candidate_answer = answers
                verdict = rate_answers(validator_client, example, baseline_answer, candidate_answer)
                result = {
                    "prompt_index": index,
                    **example,
                    "baseline_answer": baseline_answer,
                    "candidate_answer": candidate_answer,
                    "baseline_rating": verdict["baseline"]["rating"],
                    "candidate_rating": verdict["candidate"]["rating"],
                    "baseline_reason": verdict["baseline"]["reason"],
                    "candidate_reason": verdict["candidate"]["reason"],
                }
                store.add_result(
                    run_id, index, example, baseline_answer, candidate_answer, verdict,
                    speed={**speeds[0], **speeds[1]},
                )
                results.append(result)
                notify("running", {"completed": len(results), "total": config.count})
                if expired():
                    return pause()
            baseline_stats = rating_statistics([item["baseline_rating"] for item in results])
            candidate_stats = rating_statistics([item["candidate_rating"] for item in results])
            threshold = baseline_stats["mean"] - regression_std_dev * baseline_stats["std_dev"]
            passed = candidate_stats["mean"] >= threshold
            store.finish_run(run_id, "completed", passed, baseline_stats, candidate_stats, threshold)
            notify("completed", {"completed": len(results), "total": config.count})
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
    except Exception:
        if run_id is not None:
            with CapabilityStore(database) as store:
                store.finish_run(run_id, "failed", False)
        raise
