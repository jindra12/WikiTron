"""Chat-priority supervision for locally served GraphRAG jobs."""

from __future__ import annotations

import ipaddress
import json
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener

from .graphrag_compat import RAG_REQUEST_HEADER, RAG_REQUEST_HEADER_VALUE
from .rag_process import UNOBTRUSIVE_FILENAME, write_json_atomic

DEFAULT_ROUTER_URL = "http://127.0.0.1:10110"
DEFAULT_YIELD_SECONDS = 120.0
DEFAULT_POLL_SECONDS = 5.0


class UnobtrusiveError(RuntimeError):
    """The router snapshot or supervised process could not be read."""


class UnobtrusiveStopped(Exception):
    """An explicit controller stop interrupted the supervised run."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_local_api(api_base: str) -> bool:
    """Return whether an OpenAI-compatible endpoint is loopback-only."""

    if not api_base:
        return False
    parsed = urlparse(api_base if "://" in api_base else f"http://{api_base}")
    hostname = (parsed.hostname or "").lower()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def router_url(api_base: str) -> str:
    """Derive a router base URL from an OpenAI-compatible API base."""

    if not api_base:
        return ""
    parsed = urlparse(api_base if "://" in api_base else f"http://{api_base}")
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme}://{parsed.netloc}"


def resolve_settings(config: Any, *, api_base: str | None = None) -> dict[str, Any]:
    """Resolve automatic local detection and explicit unobtrusive overrides."""

    endpoint = config.api_base if api_base is None else api_base
    local = is_local_api(endpoint)
    enabled = config.unobtrusive
    if enabled is None:
        enabled = local
    return {
        "enabled": bool(enabled),
        "router_url": config.unobtrusive_router_url or (
            router_url(endpoint) if local else DEFAULT_ROUTER_URL
        ),
        "yield_seconds": float(config.unobtrusive_yield_seconds),
        "poll_seconds": float(config.unobtrusive_poll_seconds),
    }


def _event_data(event: Mapping[str, Any]) -> Mapping[str, Any] | None:
    data = event.get("data")
    if isinstance(data, str):
        data = json.loads(data)
    return data if isinstance(data, Mapping) else None


def read_inflight_snapshot(router_url: str, timeout: float = 5.0) -> list[dict[str, Any]]:
    """Read the router's initial inflight snapshot without changing router state."""

    request = Request(
        router_url.rstrip("/") + "/api/events",
        headers={"Accept": "text/event-stream"},
    )
    opener = build_opener(ProxyHandler({}))
    data_lines: list[str] = []
    try:
        with opener.open(request, timeout=timeout) as response:
            while True:
                line = response.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                if text.startswith("data:"):
                    data_lines.append(text[5:].lstrip())
                    continue
                if text.strip() or not data_lines:
                    continue
                event = json.loads("\n".join(data_lines))
                data_lines = []
                if not isinstance(event, Mapping) or event.get("type") != "inflight":
                    continue
                data = _event_data(event)
                if data is None or data.get("operation") != "snapshot":
                    continue
                requests = data.get("requests") or []
                if isinstance(requests, list):
                    return [item for item in requests if isinstance(item, dict)]
    except (OSError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise UnobtrusiveError(f"could not read router inflight snapshot: {exc}") from exc
    raise UnobtrusiveError("router did not supply an inflight snapshot")


def has_chat_requests(requests: Sequence[Mapping[str, Any]]) -> bool:
    """Return true when at least one inflight request is not tagged as RAG."""

    for request in requests:
        headers = request.get("req_headers") or {}
        if not isinstance(headers, Mapping):
            return True
        normalized = {str(key).lower(): str(value) for key, value in headers.items()}
        if normalized.get(RAG_REQUEST_HEADER.lower()) != RAG_REQUEST_HEADER_VALUE:
            return True
    return False


def _write_state(workspace: Path, settings: Mapping[str, Any], status: str, **extra: Any) -> None:
    payload = {
        "status": status,
        "router_url": settings["router_url"],
        "yield_seconds": settings["yield_seconds"],
        "poll_seconds": settings["poll_seconds"],
        "updated_at": _now(),
        **extra,
    }
    write_json_atomic(workspace / UNOBTRUSIVE_FILENAME, payload)


def _terminate_child(child: subprocess.Popen) -> None:
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def run_supervised(
    command: Sequence[str],
    *,
    cwd: str | None,
    env: Mapping[str, str],
    settings: Mapping[str, Any],
    workspace: Path,
    snapshot=read_inflight_snapshot,
    popen=subprocess.Popen,
    sleep=time.sleep,
) -> int | None:
    """Run a child, yielding to non-RAG router requests for a fixed cooldown."""

    workspace = Path(workspace)
    router_url = str(settings["router_url"])
    yield_seconds = float(settings["yield_seconds"])
    poll_seconds = float(settings["poll_seconds"])
    child: subprocess.Popen | None = None
    stop_requested = False
    resume_at = 0.0

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        if child is not None and child.poll() is None:
            child.terminate()

    previous_handlers = {
        sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        while True:
            if stop_requested:
                raise UnobtrusiveStopped()
            if child is None:
                if resume_at:
                    remaining = resume_at - time.monotonic()
                    if remaining > 0:
                        sleep(min(remaining, 1.0))
                        continue
                    resume_at = 0.0
                try:
                    requests = snapshot(router_url)
                except UnobtrusiveError as exc:
                    print(f"unobtrusive: {exc}; starting RAG", flush=True)
                    requests = None
                if stop_requested:
                    raise UnobtrusiveStopped()
                if requests is not None and has_chat_requests(requests):
                    resume_at = time.monotonic() + yield_seconds
                    _write_state(
                        workspace,
                        settings,
                        "yielded",
                        yielded_at=_now(),
                        resume_at=datetime.fromtimestamp(
                            time.time() + yield_seconds, timezone.utc
                        ).isoformat(),
                    )
                    print(
                        f"unobtrusive: chat active; RAG will resume in {yield_seconds:g} seconds",
                        flush=True,
                    )
                    continue
                child = popen(
                    list(command),
                    cwd=cwd,
                    env=dict(env),
                    stdin=subprocess.DEVNULL,
                )
                _write_state(workspace, settings, "running")
                print(f"unobtrusive: started RAG PID {child.pid}", flush=True)
            try:
                returncode = child.wait(timeout=poll_seconds)
            except subprocess.TimeoutExpired:
                pass
            else:
                if stop_requested:
                    raise UnobtrusiveStopped()
                _write_state(workspace, settings, "completed" if returncode == 0 else "failed")
                return returncode
            if stop_requested:
                raise UnobtrusiveStopped()
            try:
                requests = snapshot(router_url)
            except UnobtrusiveError as exc:
                print(f"unobtrusive: {exc}", flush=True)
                continue
            if not has_chat_requests(requests):
                continue
            _terminate_child(child)
            child = None
            resume_at = time.monotonic() + yield_seconds
            _write_state(
                workspace,
                settings,
                "yielded",
                yielded_at=_now(),
                resume_at=datetime.fromtimestamp(
                    time.time() + yield_seconds, timezone.utc
                ).isoformat(),
            )
            print(
                f"unobtrusive: chat active; RAG yielded for {yield_seconds:g} seconds",
                flush=True,
            )
    except UnobtrusiveStopped:
        if child is not None:
            _terminate_child(child)
        _write_state(workspace, settings, "stopped")
        raise
    except Exception:
        if child is not None:
            _terminate_child(child)
        _write_state(workspace, settings, "failed")
        raise
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
