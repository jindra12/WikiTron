"""Run GraphRAG without nested raw data for WikiTron's flat JSONL documents."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_STANDARD_FIELDS = {"id", "title", "text", "creation_date"}


def _drop_flat_raw_data(documents: list[Any]) -> list[Any]:
    for document in documents:
        raw = getattr(document, "raw_data", None)
        if raw is not None and set(raw).issubset(_STANDARD_FIELDS):
            document.raw_data = None
    return documents


def install_flat_jsonl_compat() -> None:
    """Avoid GraphRAG's nested Parquet struct for standard WikiTron rows."""

    from graphrag_input.structured_file_reader import StructuredFileReader

    original = StructuredFileReader.process_data_columns
    if getattr(original, "_wikitron_flat_jsonl_compat", False):
        return

    async def process_data_columns(self: Any, rows: list[dict[str, Any]], path: str) -> list[Any]:
        documents = await original(self, rows, path)
        return _drop_flat_raw_data(documents)

    process_data_columns._wikitron_flat_jsonl_compat = True
    StructuredFileReader.process_data_columns = process_data_columns


def _workspace_from_argv() -> Path | None:
    for index, argument in enumerate(sys.argv[1:]):
        if argument == "--root" and index + 2 < len(sys.argv):
            return Path(sys.argv[index + 2])
        if argument.startswith("--root="):
            return Path(argument.split("=", 1)[1])
    return None


def install_progress_compat() -> None:
    """Persist GraphRAG's console progress alongside its workspace state."""

    from graphrag.cli import index as index_cli

    base = index_cli.ConsoleWorkflowCallbacks
    if getattr(base, "_wikitron_progress_compat", False):
        return
    workspace = _workspace_from_argv()
    if workspace is None:
        return

    from .progress import ProgressReporter

    reporter = ProgressReporter(workspace / "progress.json", "graphrag")

    class PersistentConsoleWorkflowCallbacks(base):  # type: ignore[misc,valid-type]
        def workflow_start(self, name: str, instance: Any) -> None:
            super().workflow_start(name, instance)
            reporter.write({"component": "graphrag", "stage": name, "status": "running", "completed": 0})

        def progress(self, progress: Any) -> None:
            super().progress(progress)
            reporter.update(
                "index",
                completed=progress.completed_items,
                total=progress.total_items,
                description=progress.description,
            )

        def workflow_end(self, name: str, instance: Any) -> None:
            super().workflow_end(name, instance)
            reporter.update(name, "completed")

    PersistentConsoleWorkflowCallbacks._wikitron_progress_compat = True
    index_cli.ConsoleWorkflowCallbacks = PersistentConsoleWorkflowCallbacks


def main() -> None:
    install_flat_jsonl_compat()
    install_progress_compat()
    from graphrag.cli.main import app

    app()


if __name__ == "__main__":
    main()
