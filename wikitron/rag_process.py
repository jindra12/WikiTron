"""SSD-backed process controls for local GraphRAG jobs."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from .progress import load_progress, make_progress, read_progress_log, write_progress

STATE_VERSION = 1
STATE_FILENAME = "process.json"
RESULT_FILENAME = "process-result.json"
LOG_FILENAME = "process.log"
UNOBTRUSIVE_FILENAME = "unobtrusive.json"

_CHILD_PROCESSES: dict[int, subprocess.Popen] = {}


def _reap_children() -> None:
    for pid, child in list(_CHILD_PROCESSES.items()):
        if child.poll() is not None:
            del _CHILD_PROCESSES[pid]


class RagProcessError(RuntimeError):
    """A managed RAG process could not be controlled."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_json(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        raise RagProcessError(f"could not read process metadata {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RagProcessError(f"process metadata is not an object: {path}")
    return value


def _set_unobtrusive_status(workspace: Path, status: str) -> None:
    path = Path(workspace) / UNOBTRUSIVE_FILENAME
    state = _read_json(path)
    if state is None:
        return
    state["status"] = status
    state["updated_at"] = _now()
    write_json_atomic(path, state)


def _with_unobtrusive(workspace: Path, state: dict) -> dict:
    unobtrusive = _read_json(Path(workspace) / UNOBTRUSIVE_FILENAME)
    if unobtrusive is not None:
        state["unobtrusive"] = unobtrusive
    return state


def state_path(workspace: Path) -> Path:
    return Path(workspace) / STATE_FILENAME


def result_path(workspace: Path) -> Path:
    return Path(workspace) / RESULT_FILENAME


def log_path(workspace: Path) -> Path:
    return Path(workspace) / LOG_FILENAME


def _load_state(workspace: Path) -> dict:
    state = _read_json(state_path(workspace))
    if state is None:
        return {"version": STATE_VERSION, "workspace": str(workspace), "status": "stopped"}
    if state.get("version") != STATE_VERSION:
        raise RagProcessError(f"unsupported process state in {state_path(workspace)}")
    return state


def _pid_alive(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return stat.rsplit(")", 1)[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False
    except (OSError, IndexError):
        return True


def _running(state: Mapping) -> bool:
    pid = state.get("pid")
    if not _pid_alive(pid):
        return False
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(
            "utf-8", errors="replace"
        )
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return str(state.get("workspace", "")) in command


def start_job(
    workspace: Path,
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    payload: Mapping | None = None,
) -> dict:
    """Start a command in a new process group and persist its SSD state."""

    _reap_children()
    workspace = Path(workspace).resolve()
    command = list(command)
    if not command:
        raise RagProcessError("a RAG process command is required")
    existing = _load_state(workspace)
    if _running(existing):
        raise RagProcessError(f"RAG process is already running with PID {existing['pid']}")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "progress.json").unlink(missing_ok=True)
    (workspace / UNOBTRUSIVE_FILENAME).unlink(missing_ok=True)
    run_id = uuid.uuid4().hex
    job_path = workspace / f"process-{run_id}.json"
    command = [str(job_path) if item == "{job}" else item for item in command]
    working_directory = Path(cwd) if cwd is not None else Path(__file__).resolve().parent.parent
    job_payload = {
        "version": STATE_VERSION,
        "run_id": run_id,
        "workspace": str(workspace),
        "command": command,
        "cwd": str(working_directory.resolve()),
    }
    if payload is not None:
        job_payload["payload"] = dict(payload)
    write_json_atomic(job_path, job_payload)
    result_path(workspace).unlink(missing_ok=True)
    environment = dict(env) if env is not None else os.environ.copy()
    try:
        with log_path(workspace).open("a", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "wikitron.rag_worker", "--job", str(job_path)],
                cwd=str(working_directory.resolve()),
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
    except OSError as exc:
        raise RagProcessError(f"could not start RAG process: {exc}") from exc
    _CHILD_PROCESSES[process.pid] = process
    state = {
        "version": STATE_VERSION,
        "run_id": run_id,
        "workspace": str(workspace),
        "job": str(job_path),
        "pid": process.pid,
        "status": "running",
        "command": command,
        "log": str(log_path(workspace)),
        "created_at": _now(),
        "updated_at": _now(),
    }
    try:
        write_json_atomic(state_path(workspace), state)
    except Exception:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        raise
    return state


def stop_job(workspace: Path, timeout: float = 30.0) -> dict:
    """Stop the managed process group without requiring manual signal commands."""

    if timeout <= 0:
        raise RagProcessError("process stop timeout must be positive")
    _reap_children()
    workspace = Path(workspace).resolve()
    state = _load_state(workspace)
    if not _running(state):
        if state.get("status") == "running":
            state["status"] = "failed"
            state["error"] = "process exited without a result"
            state["updated_at"] = _now()
            write_json_atomic(state_path(workspace), state)
            _set_unobtrusive_status(workspace, "failed")
        return _with_unobtrusive(workspace, state)
    pid = state["pid"]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and _running(state):
            time.sleep(0.1)
        if not _running(state):
            break
    state["status"] = "stopped"
    state["stopped_at"] = _now()
    state["updated_at"] = _now()
    write_json_atomic(state_path(workspace), state)
    _set_unobtrusive_status(workspace, "stopped")
    return _with_unobtrusive(workspace, state)


def restart_job(
    workspace: Path,
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = 30.0,
    payload: Mapping | None = None,
) -> dict:
    """Stop the current process group and start a fresh managed run."""

    stop_job(workspace, timeout=timeout)
    return start_job(workspace, command, cwd=cwd, env=env, payload=payload)


def status_job(workspace: Path) -> dict:
    """Return current state, including the worker result when available."""

    _reap_children()
    workspace = Path(workspace).resolve()
    state = _load_state(workspace)
    if not state.get("pid"):
        return _with_unobtrusive(workspace, state)
    if _running(state):
        if state.get("status") != "running":
            state["status"] = "running"
            state["updated_at"] = _now()
            write_json_atomic(state_path(workspace), state)
        return _with_unobtrusive(workspace, state)
    if state.get("status") == "stopped":
        return _with_unobtrusive(workspace, state)
    result = _read_json(result_path(workspace))
    if result is not None and result.get("run_id") == state.get("run_id"):
        state["status"] = result.get("status", "failed")
        state["returncode"] = result.get("returncode")
        if result.get("error"):
            state["error"] = result["error"]
        if "result" in result:
            state["result"] = result["result"]
    elif state.get("status") == "running":
        state["status"] = "failed"
        state["error"] = "process exited without a result"
    state["finished_at"] = _now()
    state["updated_at"] = _now()
    write_json_atomic(state_path(workspace), state)
    _set_unobtrusive_status(workspace, state.get("status", "failed"))
    return _with_unobtrusive(workspace, state)


def progress_job(workspace: Path) -> dict:
    """Persist and return the latest GraphRAG progress with process state."""

    workspace = Path(workspace).resolve()
    state = status_job(workspace)
    status = state.get("status", "unknown")
    log_report = read_progress_log(log_path(workspace))
    try:
        report = load_progress(workspace / "progress.json")
    except (OSError, ValueError):
        report = log_report or make_progress("graphrag", "index", status)
    if log_report is not None and not report.get("total"):
        report["completed"] = log_report["completed"]
        report["total"] = log_report["total"]
        report["percent"] = log_report["percent"]
    report["status"] = status
    report["process"] = {
        "pid": state.get("pid"),
        "run_id": state.get("run_id"),
        "status": status,
    }
    if state.get("unobtrusive") is not None:
        report["unobtrusive"] = state["unobtrusive"]
    write_progress(workspace / "progress.json", report)
    return report
