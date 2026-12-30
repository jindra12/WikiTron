"""Run GraphRAG without nested raw data for WikiTron's flat JSONL documents."""

from __future__ import annotations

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


def main() -> None:
    install_flat_jsonl_compat()
    from graphrag.cli.main import app

    app()


if __name__ == "__main__":
    main()
