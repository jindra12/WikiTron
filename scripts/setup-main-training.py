#!/usr/bin/env python3
"""Idempotently configure the main training experiment and its SQLite results."""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wikitron.capabilities import CapabilityStore, resolve_database_path
from wikitron.config import ClientConfig, load_config
from wikitron.main_training import MainTrainingStore, update_main_training_config


def _repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _model_override(existing: ClientConfig | None, args: argparse.Namespace, prefix: str) -> ClientConfig | None:
    values = {
        field: value
        for field in ("url", "model", "api_key_env")
        if (value := getattr(args, f"{prefix}_{field}")) is not None
    }
    if not values:
        return existing
    return replace(existing or ClientConfig(), **values)


def _reset_database(path: Path) -> None:
    if path.exists():
        with sqlite3.connect(path) as connection:
            for table in (
                "main_training_results",
                "main_training_runs",
                "capability_results",
                "capability_runs",
            ):
                connection.execute(f"DROP TABLE IF EXISTS {table}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    parser.add_argument("--database", help="SQLite path; relative paths start at the repo root")
    parser.add_argument("--questions", type=int, help="number of questions; default: 3000")
    parser.add_argument("--batch-size", type=int, help="validator generation batch size")
    parser.add_argument("--output-dir", help="generated dataset directory")
    parser.add_argument("--google-api-key-env", help="Google API key environment variable")
    parser.add_argument("--google-cx-env", help="Google Custom Search engine environment variable")
    parser.add_argument("--reset-db", action="store_true", help="drop and recreate result tables")
    for prefix in ("baseline", "candidate"):
        parser.add_argument(f"--{prefix}-url", help=f"{prefix} model base URL")
        parser.add_argument(f"--{prefix}-model", help=f"{prefix} model ID")
        parser.add_argument(f"--{prefix}-api-key-env", help=f"{prefix} API key environment variable")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = _repo_path(args.config)
    try:
        if not config_path.exists():
            shutil.copyfile(ROOT / "config.example.toml", config_path)
        settings = load_config(config_path)
        overrides = {
            name: value
            for name, argument in (
                ("question_count", "questions"),
                ("batch_size", "batch_size"),
                ("database", "database"),
                ("output_dir", "output_dir"),
            )
            if (value := getattr(args, argument)) is not None
        }
        search_values = {
            name: value
            for name, argument in (
                ("api_key_env", "google_api_key_env"),
                ("cx_env", "google_cx_env"),
            )
            if (value := getattr(args, argument)) is not None
        }
        config = replace(
            settings.main_training,
            **overrides,
            search=replace(settings.main_training.search, **search_values),
            baseline=_model_override(settings.main_training.baseline, args, "baseline"),
            candidate=_model_override(settings.main_training.candidate, args, "candidate"),
        )
        config.validate()
        changed = update_main_training_config(config_path, config)
        database = resolve_database_path(config.database)
        if args.reset_db:
            _reset_database(database)
        with MainTrainingStore(database):
            pass
        with CapabilityStore(database):
            pass
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Main training configuration {'updated' if changed else 'unchanged'}: {config_path}")
    print(f"Main training database {'reset' if args.reset_db else 'ready'}: {database}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
