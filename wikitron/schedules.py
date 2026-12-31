"""CRUD and due-run support for WikiTron batch schedules."""

from __future__ import annotations

import json
import sys
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone as datetime_timezone
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .batch import DEFAULT_BATCH_DIR, BatchError, parse_duration, pause_saved_batch, run_batch
from .config import Settings
from .rag_input import RAG_OPTION_FIELDS
from .rag_process import start_job, status_job, stop_job, write_json_atomic

DEFAULT_SCHEDULE_FILE = "artifacts/batch/schedules.json"
SCHEDULE_RESULT_FILENAME = "schedule-result.json"


class ScheduleError(RuntimeError):
    """A schedule registry or schedule record is invalid."""


def _zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise ScheduleError(f"unknown timezone: {name}") from exc


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else Path(__file__).resolve().parent.parent / path


def _load(path: str | Path) -> dict[str, Any]:
    registry = _resolve(path)
    if not registry.exists():
        return {"version": 1, "schedules": []}
    try:
        value = json.loads(registry.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ScheduleError(f"could not read schedule registry {registry}: {exc}") from exc
    if value.get("version") != 1 or not isinstance(value.get("schedules"), list):
        raise ScheduleError(f"unsupported schedule registry: {registry}")
    return value


def _save(path: str | Path, registry: Mapping[str, Any]) -> None:
    registry_path = _resolve(path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = registry_path.with_name(registry_path.name + ".tmp")
    temporary.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(registry_path)


def _parse_datetime(value: str, zone: ZoneInfo) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ScheduleError(f"invalid ISO datetime {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=zone)
    return parsed.astimezone(zone)


def _timestamp(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _new_record(
    name: str,
    *,
    pipeline: str,
    kind: str,
    every: str | None,
    at: str | None,
    duration: str | None,
    timezone_name: str,
    options: Mapping[str, Any] | None,
    now: datetime | None,
    managed: bool,
) -> dict[str, Any]:
    if not name.strip():
        raise ScheduleError("schedule name cannot be empty")
    if pipeline not in {"run", "main-train"}:
        raise ScheduleError(f"unknown pipeline: {pipeline}")
    if kind not in {"interval", "once"}:
        raise ScheduleError("schedule kind must be interval or once")
    zone = _zone(timezone_name)
    current = now or datetime.now(zone)
    if current.tzinfo is None:
        current = current.replace(tzinfo=zone)
    current = current.astimezone(zone)
    if kind == "interval":
        if not every:
            raise ScheduleError("an interval schedule requires --every")
        every_seconds = parse_duration(every)
        duration_seconds = parse_duration(duration or every)
        start = _parse_datetime(at, zone) if at else current
    else:
        if not at:
            raise ScheduleError("a one-off schedule requires --at")
        every_seconds = None
        duration_seconds = parse_duration(duration or "1h")
        start = _parse_datetime(at, zone)
    timestamp = datetime.now(datetime_timezone.utc).isoformat()
    return {
        "id": uuid.uuid4().hex[:12],
        "name": name.strip(),
        "kind": kind,
        "pipeline": pipeline,
        "managed": managed,
        "enabled": True,
        "every": every,
        "every_seconds": every_seconds,
        "duration": duration or every or "1h",
        "duration_seconds": duration_seconds,
        "timezone": timezone_name,
        "start_at": _timestamp(start),
        "next_run": _timestamp(start),
        "options": dict(options or {}),
        "last_run": None,
        "last_status": None,
        "last_report": None,
        "created_at": timestamp,
        "updated_at": timestamp,
    }


def create_schedule(
    name: str,
    *,
    path: str | Path = DEFAULT_SCHEDULE_FILE,
    pipeline: str = "run",
    kind: str = "interval",
    every: str | None = None,
    at: str | None = None,
    duration: str | None = None,
    timezone_name: str = "Europe/Prague",
    options: Mapping[str, Any] | None = None,
    now: datetime | None = None,
    managed: bool = True,
) -> dict[str, Any]:
    """Create and persist an interval or one-off schedule."""

    registry = _load(path)
    record = _new_record(
        name, pipeline=pipeline, kind=kind, every=every, at=at, duration=duration,
        timezone_name=timezone_name, options=options, now=now, managed=managed,
    )
    if any(item["name"].lower() == record["name"].lower() for item in registry["schedules"]):
        raise ScheduleError(f"schedule name already exists: {record['name']}")
    registry["schedules"].append(record)
    _save(path, registry)
    return record


def list_schedules(path: str | Path = DEFAULT_SCHEDULE_FILE) -> list[dict[str, Any]]:
    return _load(path)["schedules"]


def get_schedule(schedule_id: str, path: str | Path = DEFAULT_SCHEDULE_FILE) -> dict[str, Any]:
    for record in list_schedules(path):
        if record["id"] == schedule_id:
            return record
    raise ScheduleError(f"schedule not found: {schedule_id}")


def update_schedule(
    schedule_id: str,
    *,
    path: str | Path = DEFAULT_SCHEDULE_FILE,
    name: str | None = None,
    enabled: bool | None = None,
    pipeline: str | None = None,
    kind: str | None = None,
    every: str | None = None,
    at: str | None = None,
    duration: str | None = None,
    timezone_name: str | None = None,
    options: Mapping[str, Any] | None = None,
    now: datetime | None = None,
    managed: bool | None = None,
) -> dict[str, Any]:
    """Update a schedule and recalculate its next run when timing changes."""

    registry = _load(path)
    record = next((item for item in registry["schedules"] if item["id"] == schedule_id), None)
    if record is None:
        raise ScheduleError(f"schedule not found: {schedule_id}")
    updated = dict(record)
    if pipeline is not None and pipeline not in {"run", "main-train"}:
        raise ScheduleError(f"unknown pipeline: {pipeline}")
    if kind is not None and kind not in {"interval", "once"}:
        raise ScheduleError("schedule kind must be interval or once")
    if name is not None:
        if not name.strip():
            raise ScheduleError("schedule name cannot be empty")
        updated["name"] = name.strip()
    for key, value in (
        ("enabled", enabled), ("pipeline", pipeline), ("kind", kind),
        ("timezone", timezone_name), ("managed", managed),
    ):
        if value is not None:
            updated[key] = value
    if options is not None:
        updated["options"] = {**record.get("options", {}), **dict(options)}
    timing_changed = any(value is not None for value in (every, at, timezone_name, kind))
    if timing_changed or duration is not None:
        zone = _zone(updated["timezone"])
        current = now or datetime.now(zone)
        if current.tzinfo is None:
            current = current.replace(tzinfo=zone)
        current = current.astimezone(zone)
        kind = updated["kind"]
        every_value = every if every is not None else updated.get("every")
        duration_value = duration if duration is not None else updated.get("duration")
        if kind == "interval":
            if not every_value:
                raise ScheduleError("an interval schedule requires --every")
            updated["every"] = every_value
            updated["every_seconds"] = parse_duration(every_value)
            updated["duration_seconds"] = parse_duration(duration_value or every_value)
            if timing_changed:
                at_value = at if at is not None else updated.get("start_at")
                start = _parse_datetime(at_value, zone) if at_value else current
                updated["start_at"] = _timestamp(start)
                updated["next_run"] = _timestamp(start)
        else:
            updated["every"] = None
            updated["every_seconds"] = None
            updated["duration_seconds"] = parse_duration(duration_value or "1h")
            if timing_changed:
                at_value = at if at is not None else updated.get("start_at")
                if not at_value:
                    raise ScheduleError("a one-off schedule requires --at")
                start = _parse_datetime(at_value, zone)
                updated["start_at"] = _timestamp(start)
                updated["next_run"] = _timestamp(start)
        updated["duration"] = duration_value or updated.get("every") or "1h"
    if any(
        item["id"] != schedule_id and item["name"].lower() == updated["name"].lower()
        for item in registry["schedules"]
    ):
        raise ScheduleError(f"schedule name already exists: {updated['name']}")
    updated["updated_at"] = datetime.now(datetime_timezone.utc).isoformat()
    registry["schedules"] = [updated if item["id"] == schedule_id else item for item in registry["schedules"]]
    _save(path, registry)
    return updated


def remove_schedule(schedule_id: str, path: str | Path = DEFAULT_SCHEDULE_FILE) -> dict[str, Any]:
    registry = _load(path)
    record = next((item for item in registry["schedules"] if item["id"] == schedule_id), None)
    if record is None:
        raise ScheduleError(f"schedule not found: {schedule_id}")
    registry["schedules"] = [item for item in registry["schedules"] if item["id"] != schedule_id]
    _save(path, registry)
    return record


def due_schedules(
    path: str | Path = DEFAULT_SCHEDULE_FILE, now: datetime | None = None
) -> list[dict[str, Any]]:
    records = list_schedules(path)
    due = []
    for record in records:
        if not record.get("enabled") or not record.get("next_run"):
            continue
        zone = _zone(record["timezone"])
        current = now or datetime.now(zone)
        if current.tzinfo is None:
            current = current.replace(tzinfo=zone)
        current_in_zone = current.astimezone(zone)
        if _parse_datetime(record["next_run"], zone) <= current_in_zone:
            due.append(record)
    return due


def _schedule_options(settings: Settings, record: Mapping[str, Any]) -> dict[str, Any]:
    options = record.get("options", {})
    overrides = {
        key: options[key]
        for key in ("questions", "batch_size", "database", "main_output_dir")
        if key in options
    }
    if "questions" in overrides:
        overrides["question_count"] = overrides.pop("questions")
    if "main_output_dir" in overrides:
        overrides["output_dir"] = overrides.pop("main_output_dir")
    main_config = replace(settings.main_training, **overrides)
    training_config = None
    if not options.get("skip_training", False):
        training_overrides = {
            key: options[key]
            for key in (
                "model_file", "model_revision", "model_output_dir",
                "inference_binary", "skip_model_validation",
            )
            if key in options
        }
        if options.get("input_model"):
            training_overrides["model_path"] = options["input_model"]
        training_config = replace(settings.training, **training_overrides)
    return {
        "main_config": main_config,
        "training_config": training_config,
        "capability_config": settings.capabilities,
        "input_model": options.get("input_model"),
        "no_retriever": bool(options.get("no_retriever", False)),
        "data_dir": options.get("data_dir", "data"),
        **{key: options[key] for key in RAG_OPTION_FIELDS if key in options},
    }


def _output_dir(record: Mapping[str, Any]) -> Path:
    base_output = record.get("options", {}).get("batch_output_dir", DEFAULT_BATCH_DIR)
    return _resolve(Path(base_output) / "runs" / record["id"])


def _schedule_window(record: Mapping[str, Any], current: datetime) -> tuple[datetime, datetime, Any]:
    zone = _zone(record["timezone"])
    if current.tzinfo is None:
        current = current.replace(tzinfo=zone)
    current = current.astimezone(zone)
    start = current
    return start, start + timedelta(seconds=record["duration_seconds"]), zone


def run_schedule(
    settings: Settings,
    record: Mapping[str, Any],
    *,
    start_at: datetime,
    end_at: datetime,
    output_dir: str | Path,
    reset: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run one saved schedule window and return its batch result."""

    output = _resolve(output_dir)
    try:
        result = run_batch(
            settings,
            pipeline=record["pipeline"],
            start_at=start_at,
            end_at=end_at,
            timezone_name=record["timezone"],
            output_dir=output,
            reset=reset,
            now=now,
            **_schedule_options(settings, record),
        )
        status = result["status"]
        report = result["report"]
    except Exception as exc:
        status = "failed"
        report = str(output / "report.md")
        result = {"status": status, "error": str(exc), "report": report}
    return result


def _start_managed(
    settings: Settings, record: Mapping[str, Any], now: datetime | None = None
) -> dict[str, Any]:
    output = _output_dir(record)
    (output / SCHEDULE_RESULT_FILENAME).unlink(missing_ok=True)
    start, end, _ = _schedule_window(record, now or datetime.now(_zone(record["timezone"])))
    payload = {
        "settings": asdict(settings),
        "schedule": dict(record),
        "start_at": start.isoformat(),
        "end_at": end.isoformat(),
        "output_dir": str(output),
        "reset": record.get("last_status") in {"completed", "failed"},
        "now": start.isoformat(),
    }
    return start_job(
        output,
        [sys.executable, "-m", "wikitron.schedule_batch", "--job", "{job}"],
        cwd=Path(__file__).resolve().parent.parent,
        payload=payload,
    )


def _managed_result(output_dir: Path, process: Mapping[str, Any]) -> dict[str, Any]:
    result_path = output_dir / SCHEDULE_RESULT_FILENAME
    try:
        saved = json.loads(result_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        saved = None
    if saved and saved.get("run_id") == process.get("run_id"):
        return saved
    state_path = output_dir / "state.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        state = None
    if state:
        status = state.get("status", "failed")
        if process.get("status") in {"failed", "stopped"} and status == "running":
            status = "paused" if process["status"] == "stopped" else "failed"
        return {
            "status": status,
            "report": str(output_dir / "report.md"),
            "state": state,
        }
    status = process.get("status", "failed")
    if status == "completed":
        status = "failed"
    return {"status": status, "report": str(output_dir / "report.md")}


def _advance_next_run(
    record: dict[str, Any], status: str, end: datetime, zone: Any, current: datetime
) -> None:
    if record["kind"] == "once":
        record["next_run"] = None if status in {"completed", "failed"} else end.isoformat()
        return
    next_run = _parse_datetime(record["next_run"], zone) if record.get("next_run") else current
    while next_run <= current:
        next_run += timedelta(seconds=record["every_seconds"])
    record["next_run"] = next_run.isoformat()


def _refresh_managed(path: str | Path, registry: dict[str, Any]) -> None:
    changed = False
    for record in registry["schedules"]:
        if not record.get("managed") or not record.get("active_run_id"):
            continue
        process = status_job(_output_dir(record))
        if process.get("status") == "running":
            continue
        result = _managed_result(_output_dir(record), process)
        status = result.get("status", "failed")
        record["last_status"] = status
        record["last_report"] = result.get("report", str(_output_dir(record) / "report.md"))
        record["last_finished_at"] = process.get("finished_at") or datetime.now(
            datetime_timezone.utc
        ).isoformat()
        record.pop("active_run_id", None)
        if record["kind"] == "once" and status in {"completed", "failed"}:
            record["next_run"] = None
        changed = True
    if changed:
        _save(path, registry)


def stop_schedule(schedule_id: str, *, path: str | Path = DEFAULT_SCHEDULE_FILE) -> dict[str, Any]:
    """Stop a managed schedule and persist a resumable paused result."""

    registry = _load(path)
    record = next((item for item in registry["schedules"] if item["id"] == schedule_id), None)
    if record is None:
        raise ScheduleError(f"schedule not found: {schedule_id}")
    output = _output_dir(record)
    process = stop_job(output)
    pause_saved_batch(output, {"reason": "stopped by schedule control"})
    status = "paused" if process.get("status") == "stopped" else process.get("status", "failed")
    if process.get("run_id"):
        write_json_atomic(
            output / SCHEDULE_RESULT_FILENAME,
            {
                "version": 1,
                "run_id": process["run_id"],
                "status": status,
                "report": str(output / "report.md"),
                "stopped_at": process.get("stopped_at"),
            },
        )
    record["last_status"] = status
    record["last_report"] = str(output / "report.md")
    record["updated_at"] = datetime.now(datetime_timezone.utc).isoformat()
    record.pop("active_run_id", None)
    _save(path, registry)
    return {"id": schedule_id, "name": record["name"], "status": status, "process": process}


def restart_schedule(
    settings: Settings, schedule_id: str, *, path: str | Path = DEFAULT_SCHEDULE_FILE
) -> dict[str, Any]:
    """Stop and immediately start a managed schedule from its saved output directory."""

    registry = _load(path)
    record = next((item for item in registry["schedules"] if item["id"] == schedule_id), None)
    if record is None:
        raise ScheduleError(f"schedule not found: {schedule_id}")
    if not record.get("managed"):
        raise ScheduleError(f"schedule is not managed: {schedule_id}")
    stop_job(_output_dir(record))
    pause_saved_batch(_output_dir(record), {"reason": "restarted by schedule control"})
    current = datetime.now(_zone(record["timezone"]))
    start, end, zone = _schedule_window(record, current)
    process = _start_managed(settings, record, now=current)
    record["last_run"] = current.isoformat()
    record["last_status"] = "running"
    record["last_report"] = str(_output_dir(record) / "report.md")
    record["active_run_id"] = process["run_id"]
    record["updated_at"] = datetime.now(datetime_timezone.utc).isoformat()
    _advance_next_run(record, "running", end, zone, current)
    _save(path, registry)
    return {"id": schedule_id, "name": record["name"], "status": "running", "process": process}


def schedule_status(schedule_id: str, *, path: str | Path = DEFAULT_SCHEDULE_FILE) -> dict[str, Any]:
    """Return process and saved batch state for one schedule."""

    record = get_schedule(schedule_id, path)
    output = _output_dir(record)
    process = status_job(output)
    result = _managed_result(output, process) if process.get("run_id") else None
    return {
        "id": record["id"],
        "name": record["name"],
        "managed": bool(record.get("managed")),
        "process": process,
        "result": result,
        "report": str(output / "report.md"),
    }


def run_due_schedules(
    settings: Settings,
    *,
    path: str | Path = DEFAULT_SCHEDULE_FILE,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Run due jobs, using SSD-backed managed processes for new managed schedules."""

    registry = _load(path)
    _refresh_managed(path, registry)
    due_ids = {record["id"] for record in due_schedules(path, now)}
    results = []
    for record in registry["schedules"]:
        if record["id"] not in due_ids:
            continue
        start, end, zone = _schedule_window(record, now or datetime.now(_zone(record["timezone"])))
        current = start
        output = _output_dir(record)
        if record.get("managed"):
            existing = status_job(output)
            if existing.get("status") == "running":
                results.append({
                    "id": record["id"], "name": record["name"], "status": "running",
                    "report": str(output / "report.md"), "process": existing,
                })
                continue
            process = _start_managed(settings, record, now=current)
            record["last_run"] = current.isoformat()
            record["last_status"] = "running"
            record["last_report"] = str(output / "report.md")
            record["active_run_id"] = process["run_id"]
            record["updated_at"] = datetime.now(datetime_timezone.utc).isoformat()
            _advance_next_run(record, "running", end, zone, current)
            results.append({
                "id": record["id"], "name": record["name"], "status": "running",
                "report": str(output / "report.md"), "process": process,
            })
            continue
        reset = record.get("last_status") in {"completed", "failed"}
        result = run_schedule(
            settings, record, start_at=start, end_at=end, output_dir=output,
            reset=reset, now=current,
        )
        status = result["status"]
        record["last_run"] = current.isoformat()
        record["last_status"] = status
        record["last_report"] = result["report"]
        record["updated_at"] = datetime.now(datetime_timezone.utc).isoformat()
        _advance_next_run(record, status, end, zone, current)
        results.append({"id": record["id"], "name": record["name"], **result})
    _save(path, registry)
    return results
