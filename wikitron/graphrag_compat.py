"""Run GraphRAG with WikiTron compatibility and persistent stage recovery."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

try:
    from .item_checkpoints import (
        ItemCheckpointStore,
        current_item_checkpoint_store,
        install_item_checkpoint_compat,
        item_checkpoint_context,
    )
except ImportError:
    from item_checkpoints import (
        ItemCheckpointStore,
        current_item_checkpoint_store,
        install_item_checkpoint_compat,
        item_checkpoint_context,
    )
from typing import Any

_STANDARD_FIELDS = {"id", "title", "text", "creation_date"}
RAG_REQUEST_HEADER = "X-WikiTron-RAG"
RAG_REQUEST_HEADER_VALUE = "1"
_RECOVERY_VERSION = 1
_RECOVERY_FILENAME = "recovery.json"
_WORKFLOW_OUTPUTS = {
    "load_input_documents": ("documents",),
    "create_base_text_units": ("documents", "text_units"),
    "create_final_documents": ("documents",),
    "extract_graph": ("entities", "relationships"),
    "finalize_graph": ("entities", "relationships"),
    "extract_covariates": ("covariates",),
    "create_communities": ("entities", "communities"),
    "create_final_text_units": ("text_units", "entities", "relationships"),
    "create_community_reports": ("community_reports",),
    "extract_graph_nlp": ("entities", "relationships"),
    "prune_graph": ("entities", "relationships"),
    "create_community_reports_text": ("community_reports",),
}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_recovery_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class GraphRAGRecovery:
    """Persist workflow checkpoints without relying on process memory."""

    def __init__(
        self,
        workspace: Path,
        output_dir: Path | None = None,
        signature: str | None = None,
    ):
        self.workspace = Path(workspace)
        self.output_dir = Path(output_dir) if output_dir is not None else self.workspace / "output"
        self.path = self.workspace / _RECOVERY_FILENAME
        self.signature = signature
        self.stages: dict[str, dict[str, Any]] = {}
        self.legacy_completed: set[str] = set()
        self.active: str | None = None
        self.error: str | None = None
        self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self._load_legacy_stats()
            return
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"could not read GraphRAG recovery state {self.path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError(f"unsupported GraphRAG recovery state: {self.path}")
        if payload.get("version") != _RECOVERY_VERSION or not isinstance(payload.get("stages"), dict):
            raise RuntimeError(f"unsupported GraphRAG recovery state: {self.path}")
        if self.signature is not None and payload.get("signature") != self.signature:
            self.stages = {}
            self.legacy_completed = set()
            self.active = None
            self.error = None
            self._save()
            return
        self.stages = {
            str(name): dict(value)
            for name, value in payload["stages"].items()
            if isinstance(value, dict)
        }
        self.legacy_completed = {
            name
            for name, value in self.stages.items()
            if value.get("source") == "stats.json"
        }
        self.active = payload.get("active") if isinstance(payload.get("active"), str) else None
        self.error = payload.get("error") if isinstance(payload.get("error"), str) else None

    def _load_legacy_stats(self) -> None:
        try:
            stats = json.loads((self.output_dir / "stats.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(stats, dict):
            return
        workflows = stats.get("workflows", {})
        if not isinstance(workflows, dict):
            return
        self.legacy_completed = {
            name
            for name in workflows
            if isinstance(name, str) and name in _WORKFLOW_OUTPUTS
        }
        self.stages = {
            name: {"status": "completed", "source": "stats.json"}
            for name in self.legacy_completed
        }

    @property
    def completed(self) -> set[str]:
        return {
            name
            for name, value in self.stages.items()
            if value.get("status") == "completed"
        }

    def persist(self) -> None:
        self._save()

    def _save(self) -> None:
        _write_recovery_json(
            self.path,
            {
                "version": _RECOVERY_VERSION,
                "workspace": str(self.workspace),
                "signature": self.signature,
                "stages": self.stages,
                "active": self.active,
                "error": self.error,
                "updated_at": _timestamp(),
            },
        )

    def start(self, name: str) -> None:
        self.active = name
        self.error = None
        self.stages[name] = {"status": "running", "updated_at": _timestamp()}
        self._save()

    def complete(self, name: str) -> None:
        self.stages[name] = {"status": "completed", "updated_at": _timestamp()}
        self.active = None
        self.error = None
        self._save()

    def fail(self, name: str, error: BaseException) -> None:
        self.stages[name] = {
            "status": "failed",
            "error": str(error),
            "updated_at": _timestamp(),
        }
        self.active = None
        self.error = str(error)
        self._save()


async def _persist_context(context: Any) -> None:
    storage = getattr(context, "output_storage", None)
    state = getattr(context, "state", None)
    if storage is None or not isinstance(state, dict):
        return
    additional = state.pop("additional_context", None)
    try:
        blob = json.dumps(state, indent=4, ensure_ascii=False, default=str)
    finally:
        if additional is not None:
            state["additional_context"] = additional
    await storage.set("context.json", blob)


class RecoverablePipeline:
    """Skip completed workflows and checkpoint every workflow that runs."""

    def __init__(
        self,
        pipeline: Any,
        recovery: GraphRAGRecovery,
        output_dir: Path | None = None,
    ):
        self._pipeline = pipeline
        self._recovery = recovery
        self._output_dir = output_dir
        self._discard_missing_legacy_outputs()
        self._recovery.persist()

    def names(self) -> list[str]:
        return self._pipeline.names()

    def remove(self, name: str) -> None:
        self._pipeline.remove(name)

    def run(self):
        for name, workflow in self._pipeline.run():
            if name in self._recovery.completed and self._outputs_present(name):
                continue
            yield name, self._recovering(name, workflow)

    def _discard_missing_legacy_outputs(self) -> None:
        for name in list(self._recovery.legacy_completed):
            if not self._outputs_present(name):
                self._recovery.stages.pop(name, None)
                self._recovery.legacy_completed.discard(name)

    def _outputs_present(self, name: str) -> bool:
        if name not in self._recovery.legacy_completed or self._output_dir is None:
            return True
        tables = _WORKFLOW_OUTPUTS.get(name)
        if tables is None:
            return True
        for table in tables:
            path = self._output_dir / f"{table}.parquet"
            try:
                if not path.is_file() or path.stat().st_size == 0:
                    return False
            except OSError:
                return False
        return True

    def _recovering(self, name: str, workflow: Any):
        async def run(config: Any, context: Any):
            self._recovery.start(name)
            try:
                if name == "extract_graph" and self._recovery.signature:
                    with ItemCheckpointStore(
                        self._recovery.workspace / "item_checkpoints.sqlite3",
                        self._recovery.signature,
                    ) as store, item_checkpoint_context(store):
                        result = await workflow(config, context)
                        await _persist_context(context)
                else:
                    result = await workflow(config, context)
                    await _persist_context(context)
            except Exception as exc:
                self._recovery.fail(name, exc)
                raise
            self._recovery.complete(name)
            return result

        return run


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


def _recovery_signature(workspace: Path, method: Any) -> str:
    settings_path = workspace / "settings.yaml"
    try:
        settings = "\n".join(
            line
            for line in settings_path.read_text(encoding="utf-8").splitlines()
            if not line.startswith("concurrent_requests:")
        )
    except OSError:
        settings = ""
    input_path = workspace / "input" / "wikipedia.jsonl"
    try:
        stat = input_path.stat()
        input_signature = [stat.st_size, stat.st_mtime_ns]
    except OSError:
        input_signature = None
    payload = {
        "method": getattr(method, "value", str(method)),
        "settings": settings,
        "input": input_signature,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _output_directory(workspace: Path, config: Any) -> Path | None:
    storage = getattr(config, "output_storage", None)
    if storage is None or getattr(storage, "type", None) != "file":
        return None
    base_dir = Path(getattr(storage, "base_dir", None) or "output")
    return base_dir if base_dir.is_absolute() else workspace / base_dir


def install_recovery_compat() -> None:
    """Resume completed GraphRAG workflows after a crash or reboot."""

    workspace = _workspace_from_argv()
    if workspace is None:
        return

    from graphrag.config.enums import IndexingMethod
    from graphrag.index.workflows.factory import PipelineFactory

    if getattr(PipelineFactory, "_wikitron_recovery_compat", False):
        return
    original = PipelineFactory.create_pipeline

    def create_pipeline(cls: Any, config: Any, method: Any = IndexingMethod.Standard):
        pipeline = original(config, method)
        output_dir = _output_directory(workspace, config)
        recovery = GraphRAGRecovery(
            workspace,
            output_dir,
            _recovery_signature(workspace, method),
        )
        if recovery.stages:
            recovery.persist()
        return RecoverablePipeline(pipeline, recovery, output_dir)

    PipelineFactory.create_pipeline = classmethod(create_pipeline)
    PipelineFactory._wikitron_recovery_compat = True


def install_progress_compat() -> None:
    """Persist GraphRAG's console progress alongside its workspace state."""

    from graphrag.cli import index as index_cli

    base = index_cli.ConsoleWorkflowCallbacks
    if getattr(base, "_wikitron_progress_compat", False):
        return
    workspace = _workspace_from_argv()
    if workspace is None:
        return

    try:
        from .progress import ProgressReporter, make_progress, make_workflow_progress
    except ImportError:
        from progress import ProgressReporter, make_progress, make_workflow_progress

    reporter = ProgressReporter(workspace / "progress.json", "graphrag")
    pipeline_names: list[str] = []
    completed_stages: set[str] = set()
    current_stage = "index"
    stage_completed: int | None = None
    stage_total: int | None = None

    def write(
        stage: str,
        status: str,
        completed: int | None = None,
        total: int | None = None,
        **details: Any,
    ) -> None:
        payload = make_progress(
            "graphrag", stage, status, completed=completed, total=total, **details
        )
        pipeline = make_workflow_progress(pipeline_names, completed_stages)
        if pipeline is not None:
            payload["pipeline"] = pipeline
        reporter.write(payload)

    class PersistentConsoleWorkflowCallbacks(base):  # type: ignore[misc,valid-type]
        def pipeline_start(self, names: list[str]) -> None:
            nonlocal pipeline_names, completed_stages, current_stage, stage_completed, stage_total
            super().pipeline_start(names)
            pipeline_names = list(names)
            recovery = GraphRAGRecovery(workspace)
            completed_stages = set(recovery.completed)
            current_stage = next(
                (name for name in pipeline_names if name not in completed_stages), "pipeline"
            )
            stage_completed = None
            stage_total = None
            if pipeline_names and not (set(pipeline_names) - completed_stages):
                write(
                    "pipeline",
                    "completed",
                    completed=len(pipeline_names),
                    total=len(pipeline_names),
                )
            else:
                write(current_stage, "running")

        def workflow_start(self, name: str, instance: Any) -> None:
            nonlocal current_stage, stage_completed, stage_total
            super().workflow_start(name, instance)
            current_stage = name
            stage_completed = 0
            stage_total = None
            write(name, "running", completed=0)

        def progress(self, progress: Any) -> None:
            nonlocal stage_completed, stage_total
            super().progress(progress)
            stage_completed = progress.completed_items
            store = current_item_checkpoint_store()
            if current_stage == "extract_graph" and store is not None:
                stage_completed = max(stage_completed or 0, store.count())
            stage_total = progress.total_items
            write(
                current_stage,
                "running",
                completed=stage_completed,
                total=stage_total,
                description=progress.description,
            )

        def workflow_end(self, name: str, instance: Any) -> None:
            nonlocal completed_stages, stage_completed, stage_total
            super().workflow_end(name, instance)
            completed_stages.add(name)
            if stage_total is not None and stage_total > 0:
                stage_completed = stage_total
            else:
                stage_completed = 1
                stage_total = 1
            write(name, "completed", completed=stage_completed, total=stage_total)

        def pipeline_end(self, results: list[Any]) -> None:
            nonlocal completed_stages
            super().pipeline_end(results)
            completed_stages.update(pipeline_names)
            write(
                "pipeline",
                "completed",
                completed=len(pipeline_names),
                total=len(pipeline_names),
            )

        def pipeline_error(self, error: BaseException) -> None:
            super().pipeline_error(error)
            write(current_stage, "failed", completed=stage_completed, total=stage_total, error=str(error))

    PersistentConsoleWorkflowCallbacks._wikitron_progress_compat = True
    index_cli.ConsoleWorkflowCallbacks = PersistentConsoleWorkflowCallbacks


def install_request_header_compat() -> None:
    """Tag GraphRAG LiteLLM calls so the router can distinguish them from chat."""

    try:
        import litellm
    except ImportError:
        return
    for name in ("completion", "acompletion", "embedding", "aembedding"):
        original = getattr(litellm, name, None)
        if original is None or getattr(original, "_wikitron_rag_header", False):
            continue

        def wrapped(*args, _original=original, **kwargs):
            headers = dict(kwargs.get("extra_headers") or {})
            headers.setdefault(RAG_REQUEST_HEADER, RAG_REQUEST_HEADER_VALUE)
            kwargs["extra_headers"] = headers
            return _original(*args, **kwargs)

        wrapped._wikitron_rag_header = True
        setattr(litellm, name, wrapped)


def main() -> None:
    install_request_header_compat()
    install_flat_jsonl_compat()
    install_progress_compat()
    install_recovery_compat()
    install_item_checkpoint_compat()
    from graphrag.cli.main import app

    app()


if __name__ == "__main__":
    main()
