"""Validator-driven baseline and AGENTS/Wikipedia-RAG training experiment."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .capabilities import (
    CapabilityConfig,
    _config_block,
    _toml_header,
    rating_statistics,
    resolve_database_path,
    run_capability_workflow,
)
from .clients import ChatClient, HttpRetriever, RagChatClient, Retriever, complete_batch, validator_messages
from .config import MainTrainingConfig, TrainingConfig
from .data import chat_example, write_jsonl
from .model_input import is_huggingface_repo
from .pipeline import extract_json_object
from .rag_categories import (
    load_weak_areas,
    normalize_category,
    parse_run_categories,
    resolve_training_categories,
)
from .speed import complete_with_speed, ensure_speed_columns
from .training import adapter_path, checkpoint_exists, train, train_with_deadline

def build_question_generation_prompt(
    count: int,
    offset: int,
    *,
    weak_areas: Sequence[str] = (),
    previous_prompts: Sequence[str] = (),
    model_name: str = "tested model",
    categories: Sequence[str] = (),
) -> str:
    """Ask the validator for a verified question/answer batch."""

    if count <= 0 or offset < 0:
        raise ValueError("question batch count must be positive and offset non-negative")
    if not weak_areas:
        raise ValueError("weak areas are required for question generation")
    weak_text = ", ".join(weak_areas)
    if categories:
        category_instruction = (
            "Use only these Wikipedia categories as the topics: "
            + ", ".join(categories)
            + ". Each example's 'category' field must be exactly one of those category names."
        )
    else:
        category_instruction = "Use a short subject category such as medicine, history, or geography."
    return (
        f"You are the WikiTron validator. Research reliable "
        f"sources before writing reference answers. Identify what {model_name} is likely "
        f"to get wrong. Target these weak areas: {weak_text}. Create exactly {count} diverse, "
        f"self-contained questions {offset + 1} through {offset + count}. Each answer must be "
        "correct, concise, and supported by sources. Do not repeat previous prompts.\n"
        "Return only a JSON object with an 'examples' list of exactly the requested number "
        "of objects. Each object must have non-empty string fields 'prompt', 'answer', and "
        "'category'. "
        + category_instruction
        + "\nPrevious prompts: "
        + json.dumps(list(previous_prompts), ensure_ascii=False)
    )


def parse_question_batch(
    text: str, expected_count: int, categories: Sequence[str] = ()
) -> list[dict[str, str]]:
    """Validate the validator's question/reference-answer JSON batch."""

    value = extract_json_object(text)
    raw_examples = value.get("examples")
    if not isinstance(raw_examples, list) or len(raw_examples) != expected_count:
        raise ValueError(f"validator must return exactly {expected_count} question examples")
    allowed_categories = {
        normalize_category(category).casefold(): normalize_category(category)
        for category in categories
    }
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
        if allowed_categories:
            try:
                category = normalize_category(example["category"])
            except ValueError as exc:
                raise ValueError(f"invalid generated question category: {example['category']!r}") from exc
            key = category.casefold()
            if key not in allowed_categories:
                raise ValueError(
                    f"generated question category {example['category']!r} is not one of "
                    + ", ".join(allowed_categories.values())
                )
            example["category"] = allowed_categories[key]
        examples.append(example)
    return examples


def build_grading_prompt(
    example: Mapping[str, str],
    answer: str,
    *,
    run: str,
) -> str:
    """Build a provider-neutral 0–100 correctness grading request."""

    payload = {
        "run": run,
        "question": example["prompt"],
        "reference_answer": example["answer"],
        "model_answer": answer,
    }
    return (
        "You are the WikiTron validator. Verify the factual claims in the model answer; "
        "do not trust the reference answer blindly. "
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
    example: Mapping[str, str],
    answer: str,
    *,
    run: str,
) -> dict[str, Any]:
    """Grade one answer through the validator's OpenAI-compatible API."""

    response = validator_client.complete(
        validator_messages(build_grading_prompt(example, answer, run=run)),
        max_tokens=None,
        temperature=0.0,
    )
    return parse_grade_verdict(response)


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
        self.connection.row_factory = sqlite3.Row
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
                regression_passed INTEGER,
                agents_policy TEXT NOT NULL DEFAULT '',
                categories TEXT NOT NULL DEFAULT '[]'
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
        ensure_speed_columns(self.connection, "main_training_results")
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
        agents_policy: str = "",
        categories: Sequence[str] = (),
    ) -> int:
        assert self.connection is not None
        cursor = self.connection.execute(
            """
            INSERT INTO main_training_runs
                (question_count, baseline_model, candidate_model, validator_model, status,
                 agents_policy, categories)
            VALUES (?, ?, ?, ?, 'running', ?, ?)
            """,
            (
                question_count,
                baseline_model,
                candidate_model,
                validator_model,
                agents_policy,
                json.dumps(list(categories), ensure_ascii=False),
            ),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        assert self.connection is not None
        row = self.connection.execute(
            "SELECT * FROM main_training_runs WHERE id = ?", (run_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def get_results(self, run_id: int) -> list[dict[str, Any]]:
        assert self.connection is not None
        rows = self.connection.execute(
            "SELECT * FROM main_training_results WHERE run_id = ? ORDER BY prompt_index",
            (run_id,),
        ).fetchall()
        results = []
        for row in rows:
            item = {
                "category": row["category"],
                "prompt": row["prompt"],
                "answer": row["reference_answer"],
                "baseline_answer": row["baseline_answer"],
                "baseline_verdict": {
                    "rating": row["baseline_rating"],
                    "correct": bool(row["baseline_correct"]),
                    "reason": row["baseline_reason"],
                    "sources": json.loads(row["baseline_evidence_json"]),
                },
            }
            if row["candidate_answer"] is not None:
                evidence = json.loads(row["candidate_evidence_json"] or "{}")
                item["candidate_answer"] = row["candidate_answer"]
                item["candidate_verdict"] = {
                    "rating": row["candidate_rating"],
                    "correct": bool(row["candidate_correct"]),
                    "reason": row["candidate_reason"],
                    "sources": evidence.get("sources", []),
                }
                item["candidate_evidence"] = evidence.get("retrieval", [])
            results.append(item)
        return results

    def mark_paused(self, run_id: int) -> None:
        assert self.connection is not None
        self.connection.execute(
            "UPDATE main_training_runs SET status = 'paused', passed = 0 WHERE id = ?",
            (run_id,),
        )
        self.connection.commit()

    def set_regression_run_id(self, run_id: int, regression_run_id: int) -> None:
        assert self.connection is not None
        self.connection.execute(
            "UPDATE main_training_runs SET regression_run_id = ? WHERE id = ?",
            (regression_run_id, run_id),
        )
        self.connection.commit()

    def add_baseline_result(
        self,
        run_id: int,
        index: int,
        example: Mapping[str, str],
        answer: str,
        verdict: Mapping[str, Any],
        speed: Mapping[str, Any] | None = None,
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
                json.dumps(verdict.get("sources", []), ensure_ascii=False),
            ),
        )
        if speed is not None:
            self.connection.execute(
                """
                UPDATE main_training_results SET baseline_duration_seconds = ?,
                    baseline_completion_tokens = ? WHERE run_id = ? AND prompt_index = ?
                """,
                (
                    speed.get("baseline_duration_seconds"),
                    speed.get("baseline_completion_tokens"),
                    run_id,
                    index,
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
        speed: Mapping[str, Any] | None = None,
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
                json.dumps({"sources": verdict.get("sources", []), "retrieval": rag_evidence}, ensure_ascii=False, default=str),
                run_id,
                index,
            ),
        )
        if speed is not None:
            self.connection.execute(
                """
                UPDATE main_training_results SET candidate_duration_seconds = ?,
                    candidate_completion_tokens = ?, candidate_retrieval_seconds = ?
                WHERE run_id = ? AND prompt_index = ?
                """,
                (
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


def training_example(item: Mapping[str, Any], policy: str) -> dict[str, object]:
    """Build a revision example from the baseline answer to the AGENTS/RAG answer."""

    revision_prompt = (
        f"{item['prompt']}\n\n"
        f"Previous answer:\n{item['baseline_answer']}\n"
        "Revise the previous answer using the AGENTS policy and Wikipedia RAG."
    )
    return chat_example(
        revision_prompt,
        item["candidate_answer"],
        category=item["category"],
        source="main_training",
        policy=policy,
    )


def _prepare_rag_for_training(
    retriever: Retriever | None,
    rag_config: Any | None,
    rag_workspace: str | Path | None,
    validator_client: ChatClient,
    database: Path,
    model_name: str,
) -> None:
    """Prepare the GraphRAG corpus used by the default HTTP retriever."""

    if (
        retriever is None
        or not isinstance(retriever, HttpRetriever)
        or rag_config is None
        or rag_workspace is None
        or getattr(rag_config, "rag_time_budget_hours", 0) <= 0
    ):
        return
    workspace = Path(rag_workspace)
    if not workspace.is_absolute():
        workspace = Path(__file__).resolve().parent.parent / workspace
    from .rag import initialize_rag

    initialize_rag(
        replace(rag_config, root=str(workspace.parent), size=workspace.name),
        validator_client=validator_client,
        category_database=database,
        category_model=model_name,
    )


def run_main_training(
    baseline_client: ChatClient,
    candidate_client: ChatClient,
    validator_client: ChatClient,
    retriever: Retriever | None,
    config: MainTrainingConfig,
    *,
    capability_config: CapabilityConfig | None = None,
    training_config: TrainingConfig | None = None,
    agents_policy: str | None = None,
    resume_run_id: int | None = None,
    deadline: float | None = None,
    stage_callback: Callable[[str, str, Mapping[str, Any] | None], None] | None = None,
    rag_config: Any | None = None,
    rag_workspace: str | Path | None = None,
    categories: Sequence[str] = (),
    initial_weak_areas: Sequence[str] = (),
) -> dict[str, Any]:
    """Run baseline, AGENTS/RAG gate, optional LoRA training, and regression gate."""

    config.validate()
    if training_config is not None:
        training_config.validate()
        for label, value in (
            ("GGUF checkpoint", training_config.model_path),
            ("trainer", training_config.trainer_path),
        ):
            path = Path(value)
            if not path.is_absolute():
                path = Path(__file__).resolve().parent.parent / path
            if label == "GGUF checkpoint" and is_huggingface_repo(value):
                continue
            if not path.exists():
                raise ValueError(f"{label} not found: {path}; use --skip-training to evaluate only")
    policy = agents_policy or load_agents_policy(config.agents_policy_path)
    database = resolve_database_path(config.database)
    output_dir = Path(config.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path(__file__).resolve().parent.parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rag_trainee = RagChatClient(baseline_client, retriever, policy=policy)
    capability_config = capability_config or CapabilityConfig(database=config.database)
    categories = tuple(categories)
    run_id: int | None = resume_run_id
    if run_id is None:
        initial_weak_areas = tuple(initial_weak_areas) or tuple(load_weak_areas(database))
        if not initial_weak_areas:
            raise ValueError("weak areas are required; run capability evaluation first")
        _prepare_rag_for_training(
            retriever,
            rag_config,
            rag_workspace,
            validator_client,
            database,
            _model_name(baseline_client),
        )
    adapter = None
    question_count = config.question_count
    try:
        with MainTrainingStore(database) as store:
            if run_id is None:
                if rag_config is not None:
                    categories, _ = resolve_training_categories(
                        rag_config,
                        validator_client=validator_client,
                        database_path=database,
                        model_name=_model_name(baseline_client),
                        workspace=rag_workspace,
                        weak_areas=initial_weak_areas,
                    )
                run_id = store.start_run(
                    question_count=question_count,
                    baseline_model=_model_name(baseline_client),
                    candidate_model=_model_name(candidate_client),
                    validator_model=_model_name(validator_client),
                    agents_policy=policy,
                    categories=categories,
                )
                examples: list[dict[str, Any]] = []
                seen: set[str] = set()
                weak_areas = list(initial_weak_areas)
                regression_run_id = None
            else:
                saved_run = store.get_run(run_id)
                if saved_run is None:
                    raise ValueError(f"main-training run not found: {run_id}")
                if saved_run["status"] in {"completed", "stopped"}:
                    raise ValueError(f"main-training run {run_id} is already finished")
                question_count = saved_run["question_count"]
                policy = saved_run["agents_policy"] or policy
                regression_run_id = saved_run.get("regression_run_id")
                examples = store.get_results(run_id)
                seen = {item["prompt"] for item in examples}
                weak_areas = _weak_areas(examples)
                categories = parse_run_categories(saved_run.get("categories"))

            def notify(stage: str, status: str, details: Mapping[str, Any] | None = None) -> None:
                if stage_callback is not None:
                    stage_callback(stage, status, details)

            def training_progress(payload: Mapping[str, Any]) -> None:
                notify("train", str(payload.get("status", "running")), payload)

            def write_baseline() -> None:
                write_jsonl(
                    output_dir / "baseline.jsonl",
                    (
                        chat_example(
                            item["prompt"], item["baseline_answer"],
                            category=item["category"], source="baseline",
                        )
                        for item in examples
                    ),
                )

            def pause(stage: str, reason: str) -> dict[str, Any]:
                write_baseline()
                store.mark_paused(run_id)
                details: dict[str, Any] = {"reason": reason, "run_id": run_id}
                if stage in {"generate", "answer"}:
                    details.update({"completed": len(examples), "total": question_count})
                notify(stage, "paused", details)
                return {
                    "paused": True,
                    "stage": stage,
                    "run_id": run_id,
                    "database": str(database),
                    "output_dir": str(output_dir),
                    "results": examples,
                    "categories": list(categories),
                    "passed": False,
                }

            def expired() -> bool:
                return deadline is not None and time.time() >= deadline

            if not weak_areas:
                raise ValueError("weak areas are required; run capability evaluation first")
            notify("generate", "running", {"completed": len(examples), "total": question_count})
            while len(examples) < question_count:
                if expired():
                    return pause("generate", "window ended during question generation")
                count = min(config.batch_size, question_count - len(examples))
                batch = complete_batch(
                    validator_client,
                    validator_messages(
                        build_question_generation_prompt(
                            count,
                            len(examples),
                            weak_areas=weak_areas,
                            previous_prompts=[item["prompt"] for item in examples[-32:]],
                            model_name=_model_name(baseline_client),
                            categories=categories,
                        )
                    ),
                    expected_count=count,
                    parse_batch=partial(parse_question_batch, categories=categories),
                )
                for item in batch:
                    if item["prompt"] in seen:
                        raise ValueError(f"validator generated duplicate prompt: {item['prompt']!r}")
                    if expired():
                        return pause("generate", "window ended during baseline answers")
                    seen.add(item["prompt"])
                    baseline_answer, baseline_speed = complete_with_speed(
                        baseline_client,
                        [{"role": "user", "content": item["prompt"]}],
                        prefix="baseline",
                    )
                    if not baseline_answer.strip():
                        raise ValueError("baseline model returned an empty answer")
                    verdict = grade_answer(validator_client, item, baseline_answer, run="baseline")
                    index = len(examples)
                    store.add_baseline_result(
                        run_id, index, item, baseline_answer, verdict, speed=baseline_speed
                    )
                    examples.append({**item, "baseline_answer": baseline_answer, "baseline_verdict": verdict})
                    notify("generate", "running", {"completed": len(examples), "total": question_count})
                    if expired():
                        return pause("generate", "window ended during baseline grading")
                write_baseline()
                weak_areas = _weak_areas(examples)
            notify("generate", "completed", {"completed": len(examples), "total": question_count})

            notify("answer", "running", {
                "completed": sum("candidate_answer" in item for item in examples),
                "total": question_count,
            })
            for index, item in enumerate(examples):
                if "candidate_answer" in item:
                    continue
                if expired():
                    return pause("answer", "window ended before AGENTS/RAG answers")
                rag_answer, candidate_speed = complete_with_speed(
                    rag_trainee,
                    [{"role": "user", "content": item["prompt"]}],
                    prefix="candidate",
                )
                if not rag_answer.strip():
                    raise ValueError("AGENTS/RAG model returned an empty answer")
                verdict = grade_answer(validator_client, item, rag_answer, run="candidate")
                store.add_candidate_result(
                    run_id, index, rag_answer, verdict, rag_trainee.last_evidence,
                    speed=candidate_speed,
                )
                examples[index]["candidate_answer"] = rag_answer
                examples[index]["candidate_verdict"] = verdict
                notify("answer", "running", {
                    "completed": sum("candidate_answer" in item for item in examples),
                    "total": question_count,
                })
                if expired():
                    return pause("answer", "window ended during AGENTS/RAG grading")
            notify("answer", "completed", {"completed": question_count, "total": question_count})

            baseline_ratings = [item["baseline_verdict"]["rating"] for item in examples]
            candidate_ratings = [item["candidate_verdict"]["rating"] for item in examples]
            baseline_stats = rating_statistics(baseline_ratings)
            candidate_stats = rating_statistics(candidate_ratings)
            improvement_threshold = (
                baseline_stats["mean"] + config.improvement_std_dev * baseline_stats["std_dev"]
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
                training_path = output_dir / "train.jsonl"
                write_jsonl(
                    training_path,
                    (training_example(item, policy) for item in examples),
                )
                if training_config is not None:
                    notify("train", "running")
                    training = replace(training_config, data_path=str(training_path))
                    if regression_run_id is not None:
                        adapter = str(adapter_path(training))
                        notify("train", "completed", {"resumed": True})
                    else:
                        if deadline is None:
                            adapter = str(train(training, progress_callback=training_progress))
                        else:
                            training_result = train_with_deadline(
                                training,
                                deadline=deadline,
                                resume=checkpoint_exists(training),
                                log_path=output_dir / "trainer.log",
                                progress_callback=training_progress,
                            )
                            if training_result.paused:
                                return pause("train", "window ended; LoRA checkpoint saved")
                            adapter = str(training_result.adapter)
                        notify("train", "completed")
                else:
                    notify("train", "completed", {"skipped": True})

                notify("regression", "running")
                rag_candidate = RagChatClient(candidate_client, retriever, policy=policy)
                regression_config = capability_config
                if categories:
                    regression_config = replace(
                        capability_config, capabilities=", ".join(categories)
                    )
                regression_options: dict[str, Any] = {
                    "database_path": database,
                    "regression_std_dev": config.regression_std_dev,
                }
                if deadline is not None:
                    regression_options["deadline"] = deadline
                if regression_run_id is not None:
                    regression_options["resume_run_id"] = regression_run_id
                if stage_callback is not None:
                    regression_options["stage_callback"] = stage_callback
                regression = run_capability_workflow(
                    baseline_client, rag_candidate, validator_client, regression_config,
                    **regression_options,
                )
                regression_run_id = regression["run_id"]
                if regression.get("paused"):
                    store.set_regression_run_id(run_id, regression_run_id)
                    return pause("regression", "window ended; regression progress saved")
                store.update_regression(run_id, regression)
                overall_passed = regression["passed"]
            else:
                notify("train", "completed", {"skipped": True})
                notify("regression", "completed", {"skipped": True})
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
                "categories": list(categories),
                "passed": overall_passed,
                "adapter": adapter,
            }
    except Exception:
        if run_id is not None:
            with MainTrainingStore(database) as store:
                store.mark_failed(run_id)
        raise
