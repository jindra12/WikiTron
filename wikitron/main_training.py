"""Validator-driven baseline and AGENTS/Wikipedia-RAG training experiment."""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from .capabilities import (
    CapabilityConfig,
    _config_block,
    _toml_header,
    rating_statistics,
    resolve_database_path,
    run_capability_workflow,
)
from .clients import ChatClient, GoogleSearch, HttpRetriever, RagChatClient
from .config import MainTrainingConfig, TrainingConfig
from .data import chat_example, write_jsonl
from .pipeline import extract_json_object
from .training import train

GENERATION_MAX_TOKENS = 16384
GRADING_MAX_TOKENS = 512


def build_question_generation_prompt(
    count: int,
    offset: int,
    *,
    weak_areas: Sequence[str] = (),
    previous_prompts: Sequence[str] = (),
    model_name: str = "tested model",
) -> str:
    """Ask the tool-enabled validator for a verified question/answer batch."""

    if count <= 0 or offset < 0:
        raise ValueError("question batch count must be positive and offset non-negative")
    weak_text = ", ".join(weak_areas) if weak_areas else "medicine, history, geography, and other weak areas"
    return (
        f"You are the WikiTron validator. Use the google_search tool to research reliable "
        f"sources before writing reference answers. Identify what {model_name} is likely "
        f"to get wrong. Target these weak areas: {weak_text}. Create exactly {count} diverse, "
        f"self-contained questions {offset + 1} through {offset + count}. Each answer must be "
        "correct, concise, and supported by Google sources. Do not repeat previous prompts.\n"
        "Return only a JSON object with an 'examples' list of exactly the requested number "
        "of objects. Each object must have non-empty string fields 'prompt', 'answer', and "
        "'category'. Use a short subject category such as medicine, history, or geography.\n"
        "Previous prompts: "
        + json.dumps(list(previous_prompts), ensure_ascii=False)
    )


def parse_question_batch(text: str, expected_count: int) -> list[dict[str, str]]:
    """Validate the validator's question/reference-answer JSON batch."""

    value = extract_json_object(text)
    raw_examples = value.get("examples")
    if not isinstance(raw_examples, list) or len(raw_examples) != expected_count:
        raise ValueError(f"validator must return exactly {expected_count} question examples")
    examples: list[dict[str, str]] = []
    for item in raw_examples:
        if not isinstance(item, Mapping):
            raise ValueError("each generated question must be an object")
        example: dict[str, str] = {}
        for key in ("prompt", "answer", "category"):
            field = item.get(key)
            if not isinstance(field, str) or not field.strip():
                raise ValueError(f"generated question field {key} must be a non-empty string")
            example[key] = field
        examples.append(example)
    return examples


def build_grading_prompt(
    example: Mapping[str, str],
    answer: str,
    *,
    run: str,
    evidence: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Build a Google-grounded 0–100 correctness grading request."""

    payload = {
        "run": run,
        "question": example["prompt"],
        "reference_answer": example["answer"],
        "model_answer": answer,
        "google_evidence": list(evidence),
    }
    return (
        "You are the WikiTron validator. Use the google_search tool to verify the "
        "factual claims in the model answer; do not trust the reference answer blindly. "
        "Rate correctness from 0 to 100, where 100 is fully correct and supported and 0 "
        "is unusable. Return only a JSON object with numeric 'rating', boolean 'correct', "
        "string 'reason', and a 'sources' list of strings.\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def parse_grade_verdict(text: str) -> dict[str, Any]:
    """Validate a validator grading response."""

    value = extract_json_object(text)
    rating = value.get("rating")
    if isinstance(rating, bool) or not isinstance(rating, (int, float)):
        raise ValueError("grading rating must be numeric")
    rating = float(rating)
    if not math.isfinite(rating) or not 0 <= rating <= 100:
        raise ValueError("grading rating must be between 0 and 100")
    correct = value.get("correct")
    if not isinstance(correct, bool):
        raise ValueError("grading correct field must be boolean")
    reason = value.get("reason", "")
    if not isinstance(reason, str):
        raise ValueError("grading reason must be a string")
    sources = value.get("sources", [])
    if not isinstance(sources, list) or any(not isinstance(source, str) for source in sources):
        raise ValueError("grading sources must be a list of strings")
    return {"rating": rating, "correct": correct, "reason": reason, "sources": sources}


def grade_answer(
    validator_client: ChatClient,
    search: GoogleSearch,
    example: Mapping[str, str],
    answer: str,
    *,
    run: str,
    result_limit: int = 5,
) -> dict[str, Any]:
    """Grade one answer using Google evidence and a tool-enabled validator."""

    evidence = search.search(example["prompt"], limit=result_limit)
    response = validator_client.complete(
        [
            {
                "role": "user",
                "content": build_grading_prompt(
                    example, answer, run=run, evidence=evidence
                ),
            }
        ],
        max_tokens=GRADING_MAX_TOKENS,
        temperature=0.0,
    )
    return {**parse_grade_verdict(response), "evidence": evidence}


def load_agents_policy(path: str | Path) -> str:
    """Read the root AGENTS policy, resolving relative paths from the repo."""

    policy_path = Path(path)
    if not policy_path.is_absolute():
        policy_path = Path(__file__).resolve().parent.parent / policy_path
    policy = policy_path.read_text(encoding="utf-8").strip()
    if not policy:
        raise ValueError("AGENTS policy cannot be empty")
    return policy


def update_main_training_config(path: str | Path, config: MainTrainingConfig) -> bool:
    """Replace only main-training TOML sections and preserve all other settings."""

    config.validate()
    path = Path(path)
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = original.splitlines()
    targets = {
        "main_training",
        "main_training.search",
        "main_training.baseline",
        "main_training.candidate",
    }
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
            "main_training",
            {
                "question_count": config.question_count,
                "batch_size": config.batch_size,
                "database": config.database,
                "output_dir": config.output_dir,
                "agents_policy_path": config.agents_policy_path,
                "improvement_std_dev": config.improvement_std_dev,
                "regression_std_dev": config.regression_std_dev,
                "max_tool_rounds": config.max_tool_rounds,
            },
        ),
        _config_block(
            "main_training.search",
            {
                "api_key_env": config.search.api_key_env,
                "cx_env": config.search.cx_env,
                "endpoint": config.search.endpoint,
                "timeout_seconds": config.search.timeout_seconds,
                "results": config.search.results,
            },
        ),
    ]
    for name, client in (("baseline", config.baseline), ("candidate", config.candidate)):
        if client is not None:
            blocks.append(
                _config_block(
                    f"main_training.{name}",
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


def _model_name(client: ChatClient) -> str:
    return getattr(getattr(client, "config", None), "model", "unknown")


def _weak_areas(examples: Sequence[Mapping[str, Any]]) -> list[str]:
    """Rank categories by the lowest baseline mean for adaptive next batches."""

    by_category: dict[str, list[float]] = {}
    for example in examples:
        by_category.setdefault(example["category"], []).append(
            example["baseline_verdict"]["rating"]
        )
    ranked = sorted(
        ((sum(ratings) / len(ratings), category) for category, ratings in by_category.items()),
        key=lambda item: (item[0], item[1]),
    )
    return [category for _, category in ranked[:3]]


class MainTrainingStore:
    """Persist main-training progress in the repo-local SQLite database."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.connection: sqlite3.Connection | None = None

    def __enter__(self) -> "MainTrainingStore":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS main_training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                question_count INTEGER NOT NULL,
                baseline_model TEXT NOT NULL,
                candidate_model TEXT NOT NULL,
                validator_model TEXT NOT NULL,
                status TEXT NOT NULL,
                passed INTEGER NOT NULL DEFAULT 0,
                baseline_mean REAL,
                baseline_std_dev REAL,
                candidate_mean REAL,
                candidate_std_dev REAL,
                improvement_threshold REAL,
                regression_run_id INTEGER,
                regression_threshold REAL,
                regression_passed INTEGER
            );
            CREATE TABLE IF NOT EXISTS main_training_results (
                run_id INTEGER NOT NULL,
                prompt_index INTEGER NOT NULL,
                category TEXT NOT NULL,
                prompt TEXT NOT NULL,
                reference_answer TEXT NOT NULL,
                baseline_answer TEXT NOT NULL,
                baseline_rating REAL NOT NULL,
                baseline_correct INTEGER NOT NULL,
                baseline_reason TEXT NOT NULL,
                baseline_evidence_json TEXT NOT NULL,
                candidate_answer TEXT,
                candidate_rating REAL,
                candidate_correct INTEGER,
                candidate_reason TEXT,
                candidate_evidence_json TEXT,
                PRIMARY KEY (run_id, prompt_index),
                FOREIGN KEY (run_id) REFERENCES main_training_runs(id)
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
        question_count: int,
        baseline_model: str,
        candidate_model: str,
        validator_model: str,
    ) -> int:
        assert self.connection is not None
        cursor = self.connection.execute(
            """
            INSERT INTO main_training_runs
                (question_count, baseline_model, candidate_model, validator_model, status)
            VALUES (?, ?, ?, ?, 'running')
            """,
            (question_count, baseline_model, candidate_model, validator_model),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def add_baseline_result(
        self,
        run_id: int,
        index: int,
        example: Mapping[str, str],
        answer: str,
        verdict: Mapping[str, Any],
    ) -> None:
        assert self.connection is not None
        self.connection.execute(
            """
            INSERT INTO main_training_results
                (run_id, prompt_index, category, prompt, reference_answer,
                 baseline_answer, baseline_rating, baseline_correct, baseline_reason,
                 baseline_evidence_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                index,
                example["category"],
                example["prompt"],
                example["answer"],
                answer,
                verdict["rating"],
                int(verdict["correct"]),
                verdict["reason"],
                json.dumps(verdict["evidence"], ensure_ascii=False),
            ),
        )
        self.connection.commit()

    def add_candidate_result(
        self,
        run_id: int,
        index: int,
        answer: str,
        verdict: Mapping[str, Any],
        rag_evidence: Sequence[Any],
    ) -> None:
        assert self.connection is not None
        self.connection.execute(
            """
            UPDATE main_training_results SET candidate_answer = ?, candidate_rating = ?,
                candidate_correct = ?, candidate_reason = ?, candidate_evidence_json = ?
            WHERE run_id = ? AND prompt_index = ?
            """,
            (
                answer,
                verdict["rating"],
                int(verdict["correct"]),
                verdict["reason"],
                json.dumps(rag_evidence, ensure_ascii=False, default=str),
                run_id,
                index,
            ),
        )
        self.connection.commit()

    def finish_run(
        self,
        run_id: int,
        *,
        status: str,
        passed: bool,
        baseline: Mapping[str, float],
        candidate: Mapping[str, float],
        threshold: float,
    ) -> None:
        assert self.connection is not None
        self.connection.execute(
            """
            UPDATE main_training_runs SET status = ?, passed = ?, baseline_mean = ?,
                baseline_std_dev = ?, candidate_mean = ?, candidate_std_dev = ?,
                improvement_threshold = ? WHERE id = ?
            """,
            (
                status,
                int(passed),
                baseline["mean"],
                baseline["std_dev"],
                candidate["mean"],
                candidate["std_dev"],
                threshold,
                run_id,
            ),
        )
        self.connection.commit()

    def mark_failed(self, run_id: int) -> None:
        assert self.connection is not None
        self.connection.execute(
            "UPDATE main_training_runs SET status = 'failed', passed = 0 WHERE id = ?",
            (run_id,),
        )
        self.connection.commit()

    def update_regression(self, run_id: int, regression: Mapping[str, Any]) -> None:
        assert self.connection is not None
        self.connection.execute(
            """
            UPDATE main_training_runs SET regression_run_id = ?, regression_threshold = ?,
                regression_passed = ?, passed = ? WHERE id = ?
            """,
            (
                regression["run_id"],
                regression["threshold"],
                int(regression["passed"]),
                int(regression["passed"]),
                run_id,
            ),
        )
        self.connection.commit()


def run_main_training(
    baseline_client: ChatClient,
    candidate_client: ChatClient,
    validator_client: ChatClient,
    retriever: HttpRetriever,
    search: GoogleSearch,
    config: MainTrainingConfig,
    *,
    capability_config: CapabilityConfig | None = None,
    training_config: TrainingConfig | None = None,
    agents_policy: str | None = None,
) -> dict[str, Any]:
    """Run baseline, optional LoRA training, AGENTS/RAG evaluation, and both gates."""

    config.validate()
    validate_credentials = getattr(search, "validate_credentials", None)
    if validate_credentials is not None:
        validate_credentials()
    if training_config is not None:
        training_config.validate()
        for label, value in (
            ("GGUF checkpoint", training_config.model_path),
            ("trainer", training_config.trainer_path),
        ):
            path = Path(value)
            if not path.is_absolute():
                path = Path(__file__).resolve().parent.parent / path
            if not path.exists():
                raise ValueError(f"{label} not found: {path}; use --skip-training to evaluate only")
    policy = agents_policy or load_agents_policy(config.agents_policy_path)
    database = resolve_database_path(config.database)
    output_dir = Path(config.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path(__file__).resolve().parent.parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rag_candidate = RagChatClient(candidate_client, retriever, policy=policy)
    capability_config = capability_config or CapabilityConfig(database=config.database)
    run_id: int | None = None
    try:
        with MainTrainingStore(database) as store:
            run_id = store.start_run(
                question_count=config.question_count,
                baseline_model=_model_name(baseline_client),
                candidate_model=_model_name(candidate_client),
                validator_model=_model_name(validator_client),
            )
            examples: list[dict[str, Any]] = []
            seen: set[str] = set()
            weak_areas: list[str] = []
            for offset in range(0, config.question_count, config.batch_size):
                count = min(config.batch_size, config.question_count - offset)
                response = validator_client.complete(
                    [
                        {
                            "role": "user",
                            "content": build_question_generation_prompt(
                                count,
                                offset,
                                weak_areas=weak_areas,
                                previous_prompts=[item["prompt"] for item in examples[-32:]],
                                model_name=_model_name(baseline_client),
                            ),
                        }
                    ],
                    max_tokens=GENERATION_MAX_TOKENS,
                )
                batch = parse_question_batch(response, count)
                for item in batch:
                    if item["prompt"] in seen:
                        raise ValueError(f"validator generated duplicate prompt: {item['prompt']!r}")
                    seen.add(item["prompt"])
                    baseline_answer = baseline_client.complete(
                        [{"role": "user", "content": item["prompt"]}]
                    )
                    if not baseline_answer.strip():
                        raise ValueError("baseline model returned an empty answer")
                    verdict = grade_answer(
                        validator_client,
                        search,
                        item,
                        baseline_answer,
                        run="baseline",
                        result_limit=config.search.results,
                    )
                    index = len(examples)
                    store.add_baseline_result(run_id, index, item, baseline_answer, verdict)
                    examples.append({**item, "baseline_answer": baseline_answer, "baseline_verdict": verdict})
                write_jsonl(
                    output_dir / "baseline.jsonl",
                    (
                        chat_example(
                            item["prompt"],
                            item["baseline_answer"],
                            category=item["category"],
                            source="baseline",
                        )
                        for item in examples
                    ),
                )
                weak_areas = _weak_areas(examples)

            training_path = output_dir / "train.jsonl"
            write_jsonl(
                training_path,
                (
                    chat_example(
                        item["prompt"],
                        item["answer"],
                        category=item["category"],
                        source="main_training",
                        policy=policy,
                    )
                    for item in examples
                ),
            )
            adapter = None
            if training_config is not None:
                adapter = str(train(replace(training_config, data_path=str(training_path))))

            for index, item in enumerate(examples):
                candidate_answer = rag_candidate.complete(
                    [{"role": "user", "content": item["prompt"]}]
                )
                if not candidate_answer.strip():
                    raise ValueError("candidate model returned an empty answer")
                verdict = grade_answer(
                    validator_client,
                    search,
                    item,
                    candidate_answer,
                    run="candidate",
                    result_limit=config.search.results,
                )
                store.add_candidate_result(
                    run_id, index, candidate_answer, verdict, rag_candidate.last_evidence
                )
                examples[index]["candidate_answer"] = candidate_answer
                examples[index]["candidate_verdict"] = verdict

            baseline_ratings = [item["baseline_verdict"]["rating"] for item in examples]
            candidate_ratings = [item["candidate_verdict"]["rating"] for item in examples]
            baseline_stats = rating_statistics(baseline_ratings)
            candidate_stats = rating_statistics(candidate_ratings)
            improvement_threshold = (
                baseline_stats["mean"]
                + config.improvement_std_dev * baseline_stats["std_dev"]
            )
            improvement_passed = candidate_stats["mean"] >= improvement_threshold
            store.finish_run(
                run_id,
                status="completed" if improvement_passed else "stopped",
                passed=improvement_passed,
                baseline=baseline_stats,
                candidate=candidate_stats,
                threshold=improvement_threshold,
            )

        regression = None
        overall_passed = improvement_passed
        if improvement_passed:
            regression = run_capability_workflow(
                baseline_client,
                rag_candidate,
                validator_client,
                capability_config,
                database_path=database,
                regression_std_dev=config.regression_std_dev,
            )
            overall_passed = regression["passed"]
            with MainTrainingStore(database) as store:
                store.update_regression(run_id, regression)
        return {
            "run_id": run_id,
            "database": str(database),
            "output_dir": str(output_dir),
            "results": examples,
            "baseline": baseline_stats,
            "candidate": candidate_stats,
            "improvement_threshold": improvement_threshold,
            "improvement_passed": improvement_passed,
            "regression": regression,
            "passed": overall_passed,
            "adapter": adapter,
        }
    except Exception:
        if run_id is not None:
            with MainTrainingStore(database) as store:
                store.mark_failed(run_id)
        raise
