"""Local and Hugging Face RAG inputs with disk-backed lexical retrieval."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .clients import HttpRetriever
from .config import RetrieverConfig
from .model_input import REPO_ID_PATTERN
from .resources import CommandError, run_command

SUPPORTED_SUFFIXES = {".jsonl", ".json", ".csv", ".parquet"}
TEXT_FIELDS = ("text", "passage", "content", "article", "document", "answer", "question")
RAG_OPTION_FIELDS = {
    "rag_input": "input",
    "rag_file": "file",
    "rag_revision": "revision",
    "rag_repo_type": "repo_type",
    "rag_output_dir": "output_dir",
    "rag_index": "index_path",
}


class RagInputError(CommandError):
    """A RAG input could not be downloaded, read, or indexed."""


@dataclass(frozen=True)
class RagInputResult:
    paths: tuple[Path, ...]
    source: str
    downloaded: bool
    repo_id: str = ""
    repo_type: str = ""

    @property
    def path(self) -> Path:
        return self.paths[0]


def _root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else _root() / path


def _is_local_input(value: str) -> bool:
    path = _resolve(value)
    return (
        path.exists()
        or path.suffix.lower() in SUPPORTED_SUFFIXES
        or value.startswith(("/", "./", "../"))
    )


def _data_files(root: Path) -> tuple[Path, ...]:
    return tuple(sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    ))


def _select_files(root: Path, file: str, *, allow_multiple: bool) -> tuple[Path, ...]:
    if not root.is_dir():
        raise RagInputError(f"RAG input directory not found: {root}")
    files = _data_files(root)
    if file:
        relative = Path(file)
        if relative.is_absolute() or ".." in relative.parts:
            raise RagInputError("RAG file selection must be a relative path within the input")
        candidate = root / relative
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES:
            return (candidate,)
        matches = [path for path in files if path.name == relative.name]
        if not matches:
            raise RagInputError(f"RAG file not found in downloaded input: {root}")
        if len(matches) > 1:
            names = ", ".join(str(path.relative_to(root)) for path in matches)
            raise RagInputError(f"RAG file selection is ambiguous: {file}; use a full relative path: {names}")
        return (matches[0],)
    if not files:
        raise RagInputError(f"no JSONL, JSON, CSV, or Parquet RAG files found in {root}")
    if len(files) > 1 and not allow_multiple:
        names = ", ".join(str(path.relative_to(root)) for path in files)
        raise RagInputError(f"multiple RAG data files found in {root}; use --rag-file: {names}")
    return files


def _parse_hf_source(value: str) -> tuple[str, str]:
    repo_id = value[5:] if value.startswith("hf://") else value
    repo_type = "auto"
    for prefix, candidate in (("datasets/", "dataset"), ("models/", "model")):
        if repo_id.startswith(prefix):
            repo_type = candidate
            repo_id = repo_id[len(prefix):]
            break
    if not REPO_ID_PATTERN.fullmatch(repo_id):
        raise RagInputError(
            f"invalid RAG input {value!r}; use a local path or Hugging Face namespace/repo"
        )
    return repo_id, repo_type


def _download_hf(
    repo_id: str,
    *,
    repo_type: str,
    file: str,
    revision: str,
    output_root: str | Path,
    hf_executable: str,
    timeout_seconds: float,
) -> tuple[Path, str]:
    repo_types = (repo_type,) if repo_type != "auto" else ("dataset", "model")
    errors = []
    for candidate_type in repo_types:
        local_dir = _resolve(output_root) / f"{candidate_type}__{repo_id.replace('/', '__')}"
        command = [hf_executable, "download", repo_id, "--repo-type", candidate_type]
        if file:
            command.append(file)
        else:
            for suffix in sorted(SUPPORTED_SUFFIXES):
                command.extend(["--include", f"*{suffix}"])
        command.extend(["--local-dir", str(local_dir)])
        if revision:
            command.extend(["--revision", revision])
        try:
            run_command(command, timeout_seconds=timeout_seconds)
            return local_dir, candidate_type
        except CommandError as exc:
            errors.append(f"{candidate_type}: {exc}")
    raise RagInputError(f"could not download RAG input {repo_id}: " + "; ".join(errors))


def resolve_rag_input(
    value: str,
    *,
    file: str = "",
    revision: str = "",
    repo_type: str = "auto",
    output_root: str | Path = "rag/hf",
    hf_executable: str = "hf",
    timeout_seconds: float = 86400.0,
) -> RagInputResult:
    """Resolve a local RAG file/directory or a Hugging Face repository."""

    if not isinstance(value, str) or not value.strip():
        raise RagInputError("RAG input cannot be empty")
    value = value.strip()
    if repo_type not in {"auto", "model", "dataset"}:
        raise RagInputError("RAG repo type must be auto, model, or dataset")
    if _is_local_input(value) and not value.startswith("hf://"):
        if revision:
            raise RagInputError("--rag-revision is only valid for Hugging Face inputs")
        path = _resolve(value)
        if path.is_dir():
            paths = _select_files(path, file, allow_multiple=True)
        elif path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            if file:
                raise RagInputError("--rag-file is only valid for a local directory or Hugging Face input")
            paths = (path,)
        else:
            raise RagInputError(f"local RAG input not found or unsupported: {path}")
        return RagInputResult(paths, "local", False)
    repo_id, parsed_type = _parse_hf_source(value)
    if repo_type != "auto" and parsed_type != "auto" and repo_type != parsed_type:
        raise RagInputError("explicit Hugging Face repo type does not match --rag-repo-type")
    selected_type = parsed_type if parsed_type != "auto" else repo_type
    root, downloaded_type = _download_hf(
        repo_id,
        repo_type=selected_type,
        file=file,
        revision=revision,
        output_root=output_root,
        hf_executable=hf_executable,
        timeout_seconds=timeout_seconds,
    )
    paths = _select_files(root, file, allow_multiple=False)
    return RagInputResult(paths, "huggingface", True, repo_id, downloaded_type)


def _signature(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(str(path).encode("utf-8"))
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    return digest.hexdigest()


def _row_text(row: Mapping[str, Any]) -> str:
    for key in TEXT_FIELDS:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if value is not None and not isinstance(value, (Mapping, list, tuple)):
            return str(value)
    return json.dumps(dict(row), ensure_ascii=False, default=str)


def _row_title(row: Mapping[str, Any]) -> str:
    for key in ("title", "question", "id", "source"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def _iter_rows(path: Path) -> Iterable[Mapping[str, Any]]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".jsonl":
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    value = json.loads(line)
                    if isinstance(value, list):
                        for item in value:
                            if isinstance(item, Mapping):
                                yield item
                    elif isinstance(value, Mapping):
                        yield value
                    else:
                        raise RagInputError(f"JSONL row {line_number} in {path} is not an object")
        elif suffix == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, Mapping):
                for key in ("data", "passages", "documents", "rows"):
                    if isinstance(value.get(key), list):
                        value = value[key]
                        break
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, Mapping):
                        yield item
            elif isinstance(value, Mapping):
                yield value
            else:
                raise RagInputError(f"JSON RAG input must contain objects: {path}")
        elif suffix == ".csv":
            with path.open(encoding="utf-8", newline="") as handle:
                yield from csv.DictReader(handle)
        elif suffix == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise RagInputError(f"Parquet RAG input requires pyarrow: {path}") from exc
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=1000):
                for row in batch.to_pylist():
                    if isinstance(row, Mapping):
                        yield row
        else:
            raise RagInputError(f"unsupported RAG file type: {path}")
    except RagInputError:
        raise
    except (OSError, ValueError, csv.Error) as exc:
        raise RagInputError(f"could not read RAG input {path}: {exc}") from exc


class LocalRagRetriever:
    """Retrieve evidence from local JSONL, JSON, CSV, or Parquet documents."""

    def __init__(self, paths: Sequence[Path], *, index_path: str | Path):
        self.paths = tuple(Path(path) for path in paths)
        if not self.paths:
            raise RagInputError("at least one RAG input file is required")
        self.index_path = _resolve(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_duration_seconds: float | None = None
        self.input_result: RagInputResult | None = None
        self.connection = sqlite3.connect(self.index_path)
        try:
            self._ensure_index()
        except Exception:
            self.connection.close()
            raise

    def _ensure_index(self) -> None:
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)"
        )
        signature = _signature(self.paths)
        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key = 'signature'"
        ).fetchone()
        if row and row[0] == signature:
            return
        self.connection.execute("DROP TABLE IF EXISTS documents")
        self.connection.execute(
            "CREATE VIRTUAL TABLE documents USING fts5(title, text, payload UNINDEXED, source UNINDEXED)"
        )
        count = 0
        batch = []
        for path in self.paths:
            for row in _iter_rows(path):
                payload = json.dumps(dict(row), ensure_ascii=False, default=str)
                batch.append((_row_title(row), _row_text(row), payload, str(path)))
                if len(batch) >= 1000:
                    self.connection.executemany(
                        "INSERT INTO documents(title, text, payload, source) VALUES (?, ?, ?, ?)", batch
                    )
                    count += len(batch)
                    batch = []
        if batch:
            self.connection.executemany(
                "INSERT INTO documents(title, text, payload, source) VALUES (?, ?, ?, ?)", batch
            )
            count += len(batch)
        if not count:
            raise RagInputError("RAG input contains no document rows")
        self.connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES ('signature', ?)", (signature,)
        )
        self.connection.commit()

    def search(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        if not query.strip() or limit <= 0:
            raise ValueError("query and limit must be positive")
        started = time.perf_counter()
        tokens = re.findall(r"\w+", query, flags=re.UNICODE)
        if not tokens:
            self.last_duration_seconds = time.perf_counter() - started
            return []
        match = " AND ".join('"' + token.replace('"', '""') + '"' for token in tokens)
        rows = self.connection.execute(
            "SELECT title, text, payload, source FROM documents "
            "WHERE documents MATCH ? ORDER BY bm25(documents) LIMIT ?",
            (match, limit),
        ).fetchall()
        self.last_duration_seconds = time.perf_counter() - started
        results = []
        for title, text, payload, source in rows:
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                data = {}
            results.append({"title": title, "text": text, "source": source, "data": data})
        return results

    def close(self) -> None:
        self.connection.close()


def retriever_config_from_options(
    config: RetrieverConfig, options: Mapping[str, Any] | None
) -> RetrieverConfig:
    """Apply CLI or saved-schedule RAG options to retriever configuration."""

    overrides = {
        field: options[key]
        for key, field in RAG_OPTION_FIELDS.items()
        if options and options.get(key) is not None
    }
    updated = replace(config, **overrides)
    updated.validate()
    return updated


def make_retriever(config: RetrieverConfig):
    """Build the configured HTTP or local/Hugging Face retriever."""

    if not config.input:
        return HttpRetriever(config)
    result = resolve_rag_input(
        config.input,
        file=config.file,
        revision=config.revision,
        repo_type=config.repo_type,
        output_root=config.output_dir,
        timeout_seconds=86400.0,
    )
    retriever = LocalRagRetriever(result.paths, index_path=config.index_path)
    retriever.input_result = result
    return retriever
