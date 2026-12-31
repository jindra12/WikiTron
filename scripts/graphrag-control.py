#!/usr/bin/env python3
"""Control the existing GraphRAG index process with persistent SSD state."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, help="existing GraphRAG workspace")
    parser.add_argument("--method", choices=("standard", "fast"), default="standard")
    parser.add_argument("--stop-timeout", type=float, default=30.0)
    commands = parser.add_subparsers(dest="control_command", required=True)
    for name in ("start", "stop", "restart", "refresh", "status", "progress"):
        command_parser = commands.add_parser(name)
        command_parser.add_argument("--stop-timeout", type=float, default=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = _workspace(args.workspace)
    try:
        if args.control_command in {"start", "restart", "refresh"}:
            if not (workspace / "settings.yaml").is_file():
                raise RagProcessError(
                    f"GraphRAG settings are missing; prepare {workspace} with init-rag --skip-index"
                )
            command = _command(workspace, args.method)
            environment = _environment(workspace)
        if args.control_command == "start":
            state = start_job(workspace, command, cwd=ROOT, env=environment)
        elif args.control_command in {"restart", "refresh"}:
            state = restart_job(
                workspace,
                command,
                cwd=ROOT,
                env=environment,
                timeout=args.stop_timeout,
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
