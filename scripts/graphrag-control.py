#!/usr/bin/env python3
"""Control the existing GraphRAG index process with persistent SSD state."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import replace
from pathlib import Path

from wikitron.config import RagConfig, load_config
from wikitron.env import read_env_file
from wikitron.progress import format_progress
from wikitron.rag_process import (
    RagProcessError,
    progress_job,
    restart_job,
    start_job,
    status_job,
    stop_job,
)
from wikitron.unobtrusive import resolve_settings

ROOT = Path(__file__).resolve().parent.parent


def _workspace(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def _environment(workspace: Path) -> dict[str, str]:
    environment = os.environ.copy()
    for path in (ROOT / ".env", workspace / ".env"):
        environment.update(read_env_file(path))
    return environment


def _command(workspace: Path, method: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "wikitron.graphrag_compat",
        "index",
        "--root",
        str(workspace),
        "--method",
        method,
    ]


def _workspace_api_base(workspace: Path) -> str:
    try:
        text = (workspace / "settings.yaml").read_text(encoding="utf-8")
    except OSError:
        return ""
    match = re.search(r"(?m)^\s+api_base:\s*[\"']?([^\"'\s#]+)", text)
    return match.group(1) if match else ""


def _rag_config(args: argparse.Namespace, workspace: Path) -> RagConfig:
    config_path = Path(args.config) if args.config else ROOT / "config.toml"
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    if config_path.is_file():
        settings = load_config(config_path)
        config = settings.rag
        if config.use_validator:
            config = replace(
                config,
                api_base=settings.verifier.url,
                model=settings.verifier.model,
                api_key_env=settings.verifier.api_key_env,
            )
    else:
        config = RagConfig()
    overrides = {
        name: value
        for name in (
            "unobtrusive",
            "unobtrusive_router_url",
            "unobtrusive_yield_seconds",
            "unobtrusive_poll_seconds",
        )
        if (value := getattr(args, name)) is not None
    }
    if overrides:
        config = replace(config, **overrides)
    # The existing workspace is authoritative for the endpoint used by this job.
    workspace_api_base = _workspace_api_base(workspace)
    if workspace_api_base:
        config = replace(config, api_base=workspace_api_base)
    config.validate()
    return config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, help="existing GraphRAG workspace")
    parser.add_argument("--method", choices=("standard", "fast"), default="standard")
    parser.add_argument("--stop-timeout", type=float, default=30.0)
    parser.add_argument("--config", help="WikiTron TOML/JSON configuration")
    parser.add_argument(
        "--unobtrusive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable or disable chat-priority supervision (default: automatic for local APIs)",
    )
    parser.add_argument("--unobtrusive-router-url", help="llama-swap base URL")
    parser.add_argument("--unobtrusive-yield-seconds", type=float, help="yield cooldown in seconds")
    parser.add_argument("--unobtrusive-poll-seconds", type=float, help="router polling interval")
    commands = parser.add_subparsers(dest="control_command", required=True)
    for name in ("start", "stop", "restart", "refresh", "status", "progress"):
        command_parser = commands.add_parser(name)
        command_parser.add_argument("--stop-timeout", type=float, default=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = _workspace(args.workspace)
    try:
        payload = None
        if args.control_command in {"start", "restart", "refresh"}:
            if not (workspace / "settings.yaml").is_file():
                raise RagProcessError(
                    f"GraphRAG settings are missing; prepare {workspace} with init-rag --skip-index"
                )
            command = _command(workspace, args.method)
            environment = _environment(workspace)
            unobtrusive = resolve_settings(_rag_config(args, workspace))
            if unobtrusive["enabled"]:
                payload = {"unobtrusive": unobtrusive}
        if args.control_command == "start":
            state = start_job(workspace, command, cwd=ROOT, env=environment, payload=payload)
        elif args.control_command in {"restart", "refresh"}:
            state = restart_job(
                workspace,
                command,
                cwd=ROOT,
                env=environment,
                timeout=args.stop_timeout,
                payload=payload,
            )
        elif args.control_command == "stop":
            state = stop_job(workspace, timeout=args.stop_timeout)
        elif args.control_command == "progress":
            report = progress_job(workspace)
            print(format_progress(report), file=sys.stderr)
            print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
            return 0
        else:
            state = status_job(workspace)
        print(json.dumps(state, ensure_ascii=False, indent=2, default=str))
        return 0
    except (RagProcessError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
