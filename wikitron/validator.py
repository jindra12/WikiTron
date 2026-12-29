"""Interactive, idempotent validator-model connection setup."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Sequence

from openai import OpenAI

from .config import ClientConfig, load_config
from .env import read_env_file, write_env_value

DEFAULT_URL = "http://127.0.0.1:8000/v1"
API_KEY_ENV = "WIKITRON_VALIDATOR_API_KEY"


class ValidatorError(RuntimeError):
    """Validator settings or local configuration could not be prepared."""


def _toml_value(value: object) -> str:
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def update_verifier_config(path: str | Path, settings: ClientConfig) -> bool:
    """Update only the verifier keys, preserving the rest of config.toml."""

    path = Path(path)
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = original.splitlines()
    values = {
        "url": settings.url,
        "api_key_env": settings.api_key_env,
        "reasoning_effort": settings.reasoning_effort,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "timeout_seconds": settings.timeout_seconds,
        "model": settings.model,
    }
    header = next((index for index, line in enumerate(lines) if line.strip() == "[verifier]"), None)
    if header is None:
        block = ["[verifier]"] + [f"{key} = {_toml_value(value)}" for key, value in values.items()]
        lines = lines + ([""] if lines else []) + block
    else:
        end = next(
            (index for index in range(header + 1, len(lines)) if lines[index].lstrip().startswith("[")),
            len(lines),
        )
        missing = []
        for key, value in values.items():
            pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
            index = next(
                (index for index in range(header + 1, end) if pattern.match(lines[index])),
                None,
            )
            if index is None:
                missing.append(f"{key} = {_toml_value(value)}")
            else:
                lines[index] = f"{key} = {_toml_value(value)}"
        if missing:
            lines[end:end] = missing
    updated = "\n".join(lines).rstrip() + "\n"
    if updated == original:
        # Keep repeated update runs byte-for-byte idempotent.
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(updated, encoding="utf-8")
    return True


def validate_connection(settings: ClientConfig, api_key: str) -> dict:
    """Ask the validator for exactly Hello and measure the round trip."""

    start = time.monotonic()
    try:
        client = OpenAI(api_key=api_key, base_url=settings.url, timeout=settings.timeout_seconds)
        parameters = {
            "model": settings.model,
            "messages": [{"role": "user", "content": "Reply with exactly Hello and nothing else."}],
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
        }
        if settings.reasoning_effort:
            parameters["reasoning_effort"] = settings.reasoning_effort
        response = client.chat.completions.create(**parameters)
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise ValueError("chat response content is not a string")
    except Exception as exc:
        return {
            "passed": False,
            "seconds": time.monotonic() - start,
            "error": f"{type(exc).__name__}: {exc}",
        }
    elapsed = time.monotonic() - start
    if content != "Hello":
        return {
            "passed": False,
            "seconds": elapsed,
            "error": f"expected exactly 'Hello', received {content!r}",
        }
    return {"passed": True, "seconds": elapsed, "content": content}


def _existing_verifier(path: Path) -> ClientConfig:
    if not path.exists():
        return ClientConfig()
    return load_config(path).verifier


def _prompt(label: str, default: str) -> str:
    value = input(f"{label} [{default}]: ").strip()
    return value or default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="OpenAI-compatible chat base URL")
    parser.add_argument("--api-key", help="API key (prefer --api-key-file for secrets)")
    parser.add_argument("--api-key-file", type=Path, help="file containing the API key")
    parser.add_argument("--model", help="validator model ID")
    parser.add_argument("--reasoning-effort", help="reasoning_effort value; empty disables it")
    parser.add_argument("--config", type=Path, help="local TOML configuration path")
    parser.add_argument("--env-file", type=Path, help="local dotenv path")
    parser.add_argument("--timeout", type=float, help="request timeout in seconds")
    parser.add_argument("--non-interactive", action="store_true", help="use arguments/defaults without prompts")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    config_path = args.config or root / "config.toml"
    env_path = args.env_file or root / ".env"
    try:
        existing = _existing_verifier(config_path)
        default_url = args.url if args.url is not None else existing.url or DEFAULT_URL
        default_model = args.model if args.model is not None else existing.model or "chonk"
        default_reasoning = (
            args.reasoning_effort
            if args.reasoning_effort is not None
            else existing.reasoning_effort if config_path.exists() else "low"
        )
        timeout = args.timeout if args.timeout is not None else (
            existing.timeout_seconds if config_path.exists() else 120.0
        )
        if args.non_interactive:
            url, model, reasoning = default_url, default_model, default_reasoning
        else:
            url = default_url if args.url is not None else _prompt("Validator chat URL", default_url)
            model = default_model if args.model is not None else _prompt("Validator model", default_model)
            reasoning = (
                default_reasoning
                if args.reasoning_effort is not None
                else _prompt("Reasoning effort (low/high/max; blank keeps default)", default_reasoning)
            )
        saved_key = read_env_file(env_path).get(API_KEY_ENV, "")
        if args.api_key is not None:
            api_key = args.api_key
        elif args.api_key_file is not None:
            api_key = args.api_key_file.read_text(encoding="utf-8").strip()
        elif os.environ.get(API_KEY_ENV):
            api_key = os.environ[API_KEY_ENV]
        elif not args.non_interactive:
            api_key = getpass.getpass("API key (blank keeps saved key): ").strip() or saved_key
        else:
            api_key = saved_key
        if not api_key:
            raise ValidatorError("an API key is required")
        settings = ClientConfig(
            url=url,
            model=model,
            api_key_env=API_KEY_ENV,
            reasoning_effort=reasoning,
            max_tokens=32,
            temperature=0.0,
            timeout_seconds=timeout,
        )
        settings.validate()
        config_changed = update_verifier_config(config_path, settings)
        key_changed = write_env_value(env_path, API_KEY_ENV, api_key)
        print(f"Validator configuration {'updated' if config_changed or key_changed else 'unchanged'}.")
        result = validate_connection(settings, api_key)
    except (OSError, ValueError, ValidatorError, EOFError) as exc:
        print(f"Validator setup failed: {exc}", file=sys.stderr)
        return 1
    if result["passed"]:
        print(f"Validator connection succeeded: {settings.model} returned exactly 'Hello' in {result['seconds']:.2f}s.")
    else:
        print(f"Validator connection failed after {result['seconds']:.2f}s: {result['error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
