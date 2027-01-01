"""Resumable time-window execution for WikiTron training pipelines."""

from __future__ import annotations

import json
import re
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone as datetime_timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .clients import ChatClient
from .config import MainTrainingConfig, Settings, TrainingConfig
from .data import read_jsonl, write_jsonl
from .main_training import run_main_training
from .pipeline import evaluate_dataset, generate_datasets
from .progress import load_progress, make_progress, write_progress
from .rag_input import make_retriever, retriever_config_from_options
from .training import adapter_path, checkpoint_exists, train_with_deadline
from .verifiers import ChatVerifier, CommandVerifier

DEFAULT_BATCH_DIR = "artifacts/batch"
PIPELINE_STAGES = {
    "run": ("generate", "train", "evaluate"),
    "main-train": ("generate", "answer", "train", "regression"),
}


class BatchError(RuntimeError):
    """A batch window, state file, or pipeline could not be processed."""


def _zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise BatchError(f"unknown timezone: {name}") from exc


def _root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else _root() / path


def _parse_clock(value: str) -> Any:
    try:
        parsed = datetime.strptime(value, "%H:%M").time()
    except ValueError as exc:
        raise BatchError(f"invalid time {value!r}; use HH:MM") from exc
    return parsed


def parse_duration(value: str) -> int:
    """Parse durations such as `30m`, `1h`, `2d`, or `1h30m`."""

    if not isinstance(value, str) or not value.strip():
        raise BatchError("duration must be a non-empty string such as 30m or 1h")
    parts = re.findall(r"(\d+(?:\.\d+)?)([smhdw])", value.strip().lower())
    if not parts or "".join(number + unit for number, unit in parts) != value.strip().lower():
        raise BatchError(f"invalid duration {value!r}; use values like 30m, 1h, or 2d")
    multipliers = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
    seconds = sum(float(number) * multipliers[unit] for number, unit in parts)
    if seconds <= 0:
        raise BatchError("duration must be greater than zero")
    return max(1, round(seconds))


def _window_for_date(day: Any, start: Any, end: Any, zone: ZoneInfo) -> tuple[datetime, datetime]:
    start_at = datetime.combine(day, start, tzinfo=zone)
    end_at = datetime.combine(day, end, tzinfo=zone)
    if end_at <= start_at:
        end_at += timedelta(days=1)
    return start_at, end_at


def next_window(
    now: datetime, start: str, end: str, timezone_name: str = "Europe/Prague"
) -> tuple[datetime, datetime, bool]:
    """Return the current or next window and whether `now` is inside it."""

    zone = _zone(timezone_name)
    if now.tzinfo is None:
        now = now.replace(tzinfo=zone)
    now = now.astimezone(zone)
    start_time, end_time = _parse_clock(start), _parse_clock(end)
    if start_time == end_time:
        raise BatchError("start and end times must be different")
    candidates = [
        _window_for_date(now.date() + timedelta(days=offset), start_time, end_time, zone)
        for offset in (-1, 0, 1)
    ]
    for start_at, end_at in candidates:
        if start_at <= now < end_at:
            return start_at, end_at, True
    future = [(start_at, end_at) for start_at, end_at in candidates if now < start_at]
    if not future:
        raise BatchError("could not determine the next batch window")
    start_at, end_at = min(future, key=lambda item: item[0])
    return start_at, end_at, False


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _report(state: Mapping[str, Any]) -> str:
    pipeline = state["pipeline"]
    lines = [
        "# WikiTron batch report",
        "",
        f"- Status: **{state['status']}**",
        f"- Pipeline: `{pipeline}`",
        f"- Window: `{state['window']['start']}–{state['window']['end']}` "
        f"({state['window']['timezone']})",
        f"- Updated: `{state['updated_at']}`",
        f"- Current stage: `{state.get('current_stage', 'none')}`",
    ]
    if state.get("run_id") is not None:
        lines.append(f"- Run ID: `{state['run_id']}`")
    if state.get("next_start"):
        lines.append(f"- Next start: `{state['next_start']}`")
    lines.extend(["", "## Progress", ""])
    for stage in PIPELINE_STAGES[pipeline]:
        status = state.get("stages", {}).get(stage, "pending")
        marker = "x" if status == "completed" else " "
        lines.append(f"- [{'x' if marker == 'x' else ' '}] {stage}: {status}")
    details = state.get("details", {})
    if details:
        lines.extend(["", "## Details", ""])
        for key, value in details.items():
            lines.append(f"- {key}: `{value}`")
    lines.extend([
        "",
        "The state and this report are gitignored. Use `wikitron batch --reset` "
        "with the same options to start a fresh pipeline.",
        "",
    ])
    return "\n".join(lines)


def _persist(state: dict[str, Any], output_dir: Path) -> None:
    state["updated_at"] = datetime.now(datetime_timezone.utc).isoformat()
    _write_text_atomic(output_dir / "state.json", json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    _write_text_atomic(output_dir / "report.md", _report(state))


def _write_batch_progress(
    state: Mapping[str, Any],
    output_dir: Path,
    stage: str,
    status: str,
    details: Mapping[str, Any] | None = None,
) -> None:
    path = output_dir / "progress.json"
    previous: Mapping[str, Any] = {}
    if path.exists():
        try:
            previous = load_progress(path)
        except (OSError, ValueError):
            previous = {}
    values = dict(details or {})
    same_stage = previous.get("stage") == stage
    completed = values.pop("completed", previous.get("completed") if same_stage else None)
    total = values.pop("total", previous.get("total") if same_stage else None)
    component = values.pop("component", state.get("pipeline", "batch"))
    values.pop("stage", None)
    values.pop("status", None)
    values.pop("percent", None)
    values.pop("updated_at", None)
    payload = make_progress(
        str(component), stage, status, completed=completed, total=total, **values
    )
    if state.get("run_id") is not None:
        payload["run_id"] = state["run_id"]
    write_progress(path, payload)


def _new_state(pipeline: str, start: str, end: str, timezone_name: str) -> dict[str, Any]:
    return {
        "version": 1,
        "pipeline": pipeline,
        "status": "waiting",
        "current_stage": "none",
        "stages": {stage: "pending" for stage in PIPELINE_STAGES[pipeline]},
        "window": {"start": start, "end": end, "timezone": timezone_name},
        "details": {},
        "created_at": datetime.now(datetime_timezone.utc).isoformat(),
        "updated_at": datetime.now(datetime_timezone.utc).isoformat(),
    }


def _load_state(
    output_dir: Path, pipeline: str, start: str, end: str, timezone_name: str, reset: bool
) -> dict[str, Any]:
    path = output_dir / "state.json"
    if reset or not path.exists():
        return _new_state(pipeline, start, end, timezone_name)
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BatchError(f"could not read batch state {path}: {exc}") from exc
    if state.get("pipeline") != pipeline:
        raise BatchError("batch state belongs to a different pipeline; use --reset")
    if state.get("version") != 1:
        raise BatchError("unsupported batch state version; use --reset")
    state["window"] = {"start": start, "end": end, "timezone": timezone_name}
    state.setdefault("stages", {stage: "pending" for stage in PIPELINE_STAGES[pipeline]})
    state.setdefault("details", {})
    return state


def _expired(deadline: datetime) -> bool:
    return time.time() >= deadline.timestamp()


def _pause(state: dict[str, Any], output_dir: Path, stage: str, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
    state["status"] = "paused"
    state["current_stage"] = stage
    if stage in state["stages"]:
        state["stages"][stage] = "paused"
    if details:
        state["details"].update({key: str(value) for key, value in details.items()})
    _persist(state, output_dir)
    _write_batch_progress(state, output_dir, stage, "paused", details)
    return {"status": "paused", "state": state, "report": str(output_dir / "report.md")}


def pause_saved_batch(output_dir: Path, details: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """Mark an interrupted running batch as paused without discarding its state."""

    path = output_dir / "state.json"
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BatchError(f"could not read batch state {path}: {exc}") from exc
    if state.get("status") != "running":
        return state
    stages = state.get("stages", {})
    stage = state.get("current_stage")
    if stage not in stages:
        stage = next((name for name, value in stages.items() if value == "running"), "generate")
    _pause(state, output_dir, stage, details)
    return state


def _stage(
    state: dict[str, Any], output_dir: Path, stage: str, status: str,
    details: Mapping[str, Any] | None = None,
) -> None:
    state["current_stage"] = stage
    state["stages"][stage] = status
    if status == "running":
        state["status"] = "running"
    if details:
        state["details"].update({key: str(value) for key, value in details.items()})
    _persist(state, output_dir)
    _write_batch_progress(state, output_dir, stage, status, details)


def _write_evaluation(path: Path, results: list[dict]) -> None:
    _write_text_atomic(path, json.dumps(results, ensure_ascii=False, indent=2) + "\n")


def _make_retriever(
    settings: Settings,
    no_retriever: bool,
    options: Mapping[str, Any] | None,
):
    if no_retriever:
        return None
    return make_retriever(retriever_config_from_options(settings.retriever, options))


def _run_simple_pipeline(
    settings: Settings,
    state: dict[str, Any],
    output_dir: Path,
    deadline: datetime,
    *,
    input_model: str | None,
    no_retriever: bool,
    data_dir: Path,
    training_config: TrainingConfig | None = None,
    retriever_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    stages = state["stages"]

    def stage_callback(stage: str, status: str, details: Mapping[str, Any] | None = None) -> None:
        _stage(state, output_dir, stage, status, details)

    def training_progress(payload: Mapping[str, Any]) -> None:
        report = dict(payload)
        report.setdefault("component", "lora")
        if state.get("run_id") is not None:
            report["run_id"] = state["run_id"]
        write_progress(output_dir / "progress.json", report)

    if _expired(deadline):
        return _pause(state, output_dir, "generate", {"reason": "window ended before generation"})
    if stages["generate"] != "completed":
        _stage(state, output_dir, "generate", "running")
        datasets = generate_datasets(
            ChatClient(settings.trainee), settings.datasets, progress_callback=stage_callback
        )
        data_dir.mkdir(parents=True, exist_ok=True)
        for name, examples in datasets.items():
            filename = "train.jsonl" if name == "training" else f"{name}.jsonl"
            write_jsonl(data_dir / filename, examples)
        _stage(state, output_dir, "generate", "completed", {"dataset_dir": data_dir})
    if _expired(deadline):
        return _pause(state, output_dir, "train", {"reason": "window ended before training"})
    if stages["train"] != "completed":
        _stage(state, output_dir, "train", "running")
        training = training_config or settings.training
        if input_model:
            training = replace(training, model_path=input_model)
        training = replace(training, data_path=str(data_dir / "train.jsonl"))
        result = train_with_deadline(
            training,
            deadline=deadline.timestamp(),
            resume=checkpoint_exists(training),
            log_path=output_dir / "trainer.log",
            progress_callback=training_progress,
        )
        state["details"]["trainer_log"] = str(output_dir / "trainer.log")
        if result.paused:
            state["training_resume"] = True
            return _pause(state, output_dir, "train", {
                "reason": "window ended; trainer checkpoint saved",
                "trainer_returncode": result.returncode,
            })
        _stage(state, output_dir, "train", "completed", {"adapter": adapter_path(training)})
    if _expired(deadline):
        return _pause(state, output_dir, "evaluate", {"reason": "window ended before evaluation"})
    if stages["evaluate"] != "completed":
        _stage(state, output_dir, "evaluate", "running")
        verifier = (
            CommandVerifier(settings.verifier_command, timeout_seconds=settings.verifier.timeout_seconds)
            if settings.verifier_command
            else ChatVerifier(ChatClient(settings.verifier))
        )
        retriever = _make_retriever(settings, no_retriever, retriever_options)
        results = evaluate_dataset(
            verifier,
            read_jsonl(data_dir / "final_validation.jsonl"),
            retriever,
            progress_callback=stage_callback,
        )
        evaluation = output_dir / "evaluation.json"
        _write_evaluation(evaluation, results)
        _stage(state, output_dir, "evaluate", "completed", {"evaluation": evaluation})
    state["status"] = "completed"
    state["current_stage"] = "complete"
    state["details"].pop("reason", None)
    _persist(state, output_dir)
    return {"status": "completed", "state": state, "report": str(output_dir / "report.md")}


def _run_main_pipeline(
    settings: Settings,
    state: dict[str, Any],
    output_dir: Path,
    deadline: datetime,
    *,
    main_config: MainTrainingConfig,
    training_config: TrainingConfig | None,
    capability_config: Any,
    input_model: str | None,
    no_retriever: bool = False,
    retriever_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if training_config is not None and input_model:
        training_config = replace(training_config, model_path=input_model)

    def callback(stage: str, status: str, details: Mapping[str, Any] | None = None) -> None:
        if stage in state["stages"]:
            _stage(state, output_dir, stage, status, details)
        elif status == "paused":
            state["status"] = "paused"
            _persist(state, output_dir)

    result = run_main_training(
        ChatClient(main_config.baseline or settings.trainee),
        ChatClient(main_config.candidate or settings.capabilities.candidate or settings.trainee),
        ChatClient(settings.verifier),
        _make_retriever(settings, no_retriever, retriever_options),
        main_config,
        capability_config=capability_config,
        training_config=training_config,
        resume_run_id=state.get("run_id"),
        deadline=deadline.timestamp(),
        stage_callback=callback,
        rag_config=settings.rag,
        rag_workspace=str(Path(settings.rag.root) / settings.rag.size),
    )
    state["run_id"] = result["run_id"]
    if result.get("paused"):
        return _pause(state, output_dir, result.get("stage", "train"), {
            "reason": "window ended; main-training progress saved",
            "run_id": result["run_id"],
        })
    for stage in PIPELINE_STAGES["main-train"]:
        state["stages"][stage] = "completed"
    state["status"] = "completed" if result["passed"] else "failed"
    state["current_stage"] = "complete"
    state["details"].update({
        "run_id": result["run_id"],
        "improvement_passed": result["improvement_passed"],
        "regression_passed": result["regression"]["passed"] if result.get("regression") else False,
    })
    _persist(state, output_dir)
    return {"status": state["status"], "state": state, "report": str(output_dir / "report.md")}


def run_batch(
    settings: Settings,
    *,
    pipeline: str = "run",
    start: str | None = None,
    end: str | None = None,
    duration: str | None = None,
    start_at: datetime | None = None,
    end_at: datetime | None = None,
    timezone_name: str = "Europe/Prague",
    output_dir: str | Path = DEFAULT_BATCH_DIR,
    reset: bool = False,
    wait: bool = False,
    input_model: str | None = None,
    no_retriever: bool = False,
    data_dir: str | Path = "data",
    main_config: MainTrainingConfig | None = None,
    training_config: TrainingConfig | None = None,
    capability_config: Any = None,
    rag_input: str | None = None,
    rag_file: str | None = None,
    rag_revision: str | None = None,
    rag_repo_type: str | None = None,
    rag_output_dir: str | None = None,
    rag_index: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run one batch window, preserving state for the next invocation."""

    retriever_options = {
        key: value
        for key, value in {
            "rag_input": rag_input,
            "rag_file": rag_file,
            "rag_revision": rag_revision,
            "rag_repo_type": rag_repo_type,
            "rag_output_dir": rag_output_dir,
            "rag_index": rag_index,
        }.items()
        if value is not None
    }
    if pipeline not in PIPELINE_STAGES:
        raise BatchError(f"unknown pipeline: {pipeline}")
    if duration is not None and (start is not None or end is not None or start_at is not None or end_at is not None):
        raise BatchError("--for cannot be combined with an explicit window")
    if duration is None and (start is None or end is None) and start_at is None and end_at is None:
        raise BatchError("provide --start/--end, --for, or an explicit schedule window")
    if (start_at is None) != (end_at is None):
        raise BatchError("explicit batch windows require both start and end")
    output = _resolve(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "state.json"
    previous_window = None
    if state_path.exists() and not reset:
        try:
            previous_window = json.loads(state_path.read_text(encoding="utf-8")).get("window")
        except (OSError, json.JSONDecodeError):
            previous_window = None
    state = _load_state(output, pipeline, start or "", end or "", timezone_name, reset)
    zone = _zone(timezone_name)
    current = now or datetime.now(zone)
    if current.tzinfo is None:
        current = current.replace(tzinfo=zone)
    current = current.astimezone(zone)
    relative = duration is not None or start_at is not None
    if relative and previous_window and state.get("status") == "paused":
        try:
            previous_end = datetime.fromisoformat(previous_window["end"])
            if current < previous_end:
                start_at = datetime.fromisoformat(previous_window["start"])
                end_at = previous_end
        except (KeyError, TypeError, ValueError):
            pass
    if duration is not None:
        if start_at is None:
            start_at = current
        if end_at is None:
            end_at = start_at + timedelta(seconds=parse_duration(duration))
    if start_at is not None or end_at is not None:
        if start_at.tzinfo is None:
            start_at = start_at.replace(tzinfo=zone)
        if end_at.tzinfo is None:
            end_at = end_at.replace(tzinfo=zone)
        start_at, end_at = start_at.astimezone(zone), end_at.astimezone(zone)
        if end_at <= start_at:
            raise BatchError("batch window end must be after its start")
        inside = True
        state["window"] = {
            "start": start_at.isoformat(), "end": end_at.isoformat(),
            "timezone": timezone_name,
        }
        if duration is not None:
            state["window"]["duration"] = duration
    else:
        start_at, end_at, inside = next_window(current, start, end, timezone_name)
        state["window"] = {"start": start, "end": end, "timezone": timezone_name}
    if not inside:
        state["status"] = "waiting"
        state["next_start"] = start_at.isoformat()
        state["current_stage"] = "waiting"
        _persist(state, output)
        if not wait:
            return {"status": "waiting", "state": state, "report": str(output / "report.md")}
        time.sleep(max(0.0, (start_at - datetime.now(zone)).total_seconds()))
        current = datetime.now(zone)
        start_at, end_at, inside = next_window(current, start, end, timezone_name)
        if not inside:
            raise BatchError("the batch window did not start after waiting")
    state.pop("next_start", None)
    state["status"] = "running"
    _persist(state, output)
    try:
        if pipeline == "run":
            return _run_simple_pipeline(
                settings, state, output, end_at, input_model=input_model,
                no_retriever=no_retriever, data_dir=_resolve(data_dir),
                training_config=training_config, retriever_options=retriever_options,
            )
        return _run_main_pipeline(
            settings, state, output, end_at,
            main_config=main_config or settings.main_training,
            training_config=training_config,
            capability_config=capability_config or settings.capabilities,
            input_model=input_model,
            no_retriever=no_retriever,
            retriever_options=retriever_options,
        )
    except Exception as exc:
        state["status"] = "failed"
        state["details"]["error"] = str(exc)
        _persist(state, output)
        raise
