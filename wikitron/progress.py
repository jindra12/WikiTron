"""Atomic, human-readable progress reports shared by WikiTron workers."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


_GRAPH_RAG_PROGRESS = re.compile(r"chunker progress:\s*(\d+)\s*/\s*(\d+)")
_GRAPH_RAG_CONSOLE_PROGRESS = re.compile(r"(?:^|[\r\n])[ \t]*(\d+)[ \t]*/[ \t]*(\d+)[ \t]*(?=[\r\n]|$)")
_TRAINER_PROGRESS = re.compile(r"\bdata=(\d+)/(\d+)")


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_progress(
    component: str,
    stage: str,
    status: str = "running",
    *,
    completed: int | None = None,
    total: int | None = None,
    **details: Any,
) -> dict[str, Any]:
    """Build a serializable progress payload with a derived percentage."""

    payload: dict[str, Any] = {
        "component": component,
        "stage": stage,
        "status": status,
        "updated_at": _timestamp(),
    }
    if completed is not None:
        payload["completed"] = int(completed)
    if total is not None:
        payload["total"] = int(total)
    if completed is not None and total is not None and total > 0:
        payload["percent"] = round(100.0 * int(completed) / int(total), 2)
    payload.update(details)
    return payload


def make_workflow_progress(names: list[str], completed: set[str]) -> dict[str, Any] | None:
    """Describe pipeline completion separately from the active workflow's items."""

    if not names:
        return None
    completed_names = [name for name in names if name in completed]
    pending_names = [name for name in names if name not in completed]
    total = len(names)
    return {
        "completed": len(completed_names),
        "total": total,
        "percent": round(100.0 * len(completed_names) / total, 2),
        "completed_workflows": completed_names,
        "pending_workflows": pending_names,
    }


def write_progress(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomically replace a progress report, including for concurrent readers."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return destination


def read_progress_log(path: str | Path) -> dict[str, Any] | None:
    """Read the latest GraphRAG or LoRA progress line from a worker log."""

    source = Path(path)
    if not source.is_file():
        return None
    text = source.read_text(encoding="utf-8", errors="replace")
    matches: list[tuple[int, str, int, int]] = []
    for match in _GRAPH_RAG_PROGRESS.finditer(text):
        matches.append((match.start(), "graphrag", int(match.group(1)), int(match.group(2))))
    for match in _GRAPH_RAG_CONSOLE_PROGRESS.finditer(text):
        matches.append((match.start(), "graphrag", int(match.group(1)), int(match.group(2))))
    for match in _TRAINER_PROGRESS.finditer(text):
        matches.append((match.start(), "lora", int(match.group(1)), int(match.group(2))))
    if not matches:
        return None
    _, component, completed, total = max(matches, key=lambda item: item[0])
    return make_progress(
        component,
        "index" if component == "graphrag" else "train",
        completed=completed,
        total=total,
        source=str(source),
    )


def load_progress(path: str | Path) -> dict[str, Any]:
    """Load either an atomic JSON report or a raw worker log."""

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        report = read_progress_log(source)
        if report is None:
            raise ValueError(f"no progress report or recognized progress log: {source}")
        return report
    if not isinstance(payload, dict):
        raise ValueError(f"progress report must contain a JSON object: {source}")
    return payload


def format_progress(payload: Mapping[str, Any]) -> str:
    """Format one progress report for a terminal."""

    component = payload.get("component", "job")
    stage = payload.get("stage", "run")
    status = payload.get("status", "unknown")
    completed = payload.get("completed")
    total = payload.get("total")
    prefix = f"{component} {stage} ({status})"
    pipeline = payload.get("pipeline")
    pipeline_suffix = ""
    if isinstance(pipeline, dict) and pipeline.get("total"):
        pipeline_suffix = (
            f"; pipeline {pipeline.get('percent', 0)}% "
            f"({pipeline.get('completed', 0)}/{pipeline.get('total', 0)} workflows)"
        )
    if completed is not None and total is not None and total:
        percent = payload.get("percent")
        if percent is None:
            percent = round(100.0 * float(completed) / float(total), 2)
        return f"{prefix}: {completed}/{total} ({percent}%){pipeline_suffix}"
    if completed is not None:
        return f"{prefix}: {completed} completed{pipeline_suffix}"
    return f"{prefix}{pipeline_suffix}"


class ProgressReporter:
    """Write reports for one component and adapt existing stage callbacks."""

    def __init__(self, path: str | Path, component: str, *, echo: bool = False):
        self.path = Path(path)
        self.component = component
        self.echo = echo
        self.completed: int | None = None
        self.total: int | None = None

    def write(self, payload: Mapping[str, Any]) -> None:
        data = dict(payload)
        data.setdefault("component", self.component)
        data.setdefault("stage", "run")
        data.setdefault("status", "running")
        data.setdefault("updated_at", _timestamp())
        if "completed" in data:
            self.completed = None if data["completed"] is None else int(data["completed"])
        if "total" in data:
            self.total = None if data["total"] is None else int(data["total"])
        completed = data.get("completed")
        total = data.get("total")
        if completed is not None and total is not None and total:
            data["percent"] = round(100.0 * int(completed) / int(total), 2)
        else:
            data.pop("percent", None)
        write_progress(self.path, data)
        if self.echo:
            print(format_progress(data), file=sys.stderr, flush=True)

    def update(
        self,
        stage: str,
        status: str = "running",
        *,
        completed: int | None = None,
        total: int | None = None,
        **details: Any,
    ) -> None:
        if completed is None:
            completed = self.completed
        if total is None:
            total = self.total
        self.write(make_progress(self.component, stage, status, completed=completed, total=total, **details))

    def stage_callback(
        self,
        stage: str,
        status: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        values = dict(details or {})
        completed = values.pop("completed", self.completed)
        total = values.pop("total", self.total)
        self.update(stage, status, completed=completed, total=total, **values)
