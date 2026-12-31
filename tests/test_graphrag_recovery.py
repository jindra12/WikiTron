import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from wikitron.graphrag_compat import GraphRAGRecovery, RecoverablePipeline, _recovery_signature
from wikitron.rag import RagConfig, configure_settings
from wikitron.rag_installer import configure_settings as configure_standalone_settings


class FakePipeline:
    def __init__(self, workflows):
        self.workflows = list(workflows)

    def names(self):
        return [name for name, _ in self.workflows]

    def run(self):
        yield from self.workflows

    def remove(self, name):
        self.workflows = [item for item in self.workflows if item[0] != name]


class GraphRAGRecoveryTests(unittest.TestCase):
    def test_completed_stage_and_context_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            storage = SimpleNamespace(values={})

            async def set_value(key, value):
                storage.values[key] = value

            storage.set = set_value
            context = SimpleNamespace(
                output_storage=storage,
                state={"additional_context": {"keep": True}, "value": "before"},
            )

            async def first(_config, context):
                context.state["value"] = "after"
                return SimpleNamespace(result=None, stop=False)

            async def second(_config, _context):
                return SimpleNamespace(result=None, stop=False)

            workflows = [("first", first), ("second", second)]
            recovery = GraphRAGRecovery(workspace)
            pipeline = RecoverablePipeline(FakePipeline(workflows), recovery)
            remaining = dict(pipeline.run())
            asyncio.run(remaining["first"](None, context))

            self.assertEqual(recovery.completed, {"first"})
            self.assertEqual(json.loads(storage.values["context.json"])["value"], "after")
            self.assertNotIn("additional_context", json.loads(storage.values["context.json"]))
            self.assertEqual(context.state["additional_context"], {"keep": True})

            restarted = GraphRAGRecovery(workspace)
            remaining_names = [
                name
                for name, _ in RecoverablePipeline(FakePipeline(workflows), restarted).run()
            ]
            self.assertEqual(remaining_names, ["second"])

    def test_failed_stage_is_not_marked_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)

            async def broken(_config, _context):
                raise RuntimeError("boom")

            recovery = GraphRAGRecovery(workspace)
            pipeline = RecoverablePipeline(FakePipeline([("broken", broken)]), recovery)
            remaining = dict(pipeline.run())
            with self.assertRaisesRegex(RuntimeError, "boom"):
                asyncio.run(remaining["broken"](None, SimpleNamespace()))

            payload = json.loads(recovery.path.read_text(encoding="utf-8"))
            self.assertEqual(payload["stages"]["broken"]["status"], "failed")
            restarted = GraphRAGRecovery(workspace)
            self.assertNotIn("broken", restarted.completed)

    def test_legacy_stats_require_persistent_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            output = workspace / "output"
            output.mkdir()
            (output / "stats.json").write_text(
                json.dumps(
                    {
                        "workflows": {
                            "load_input_documents": {},
                            "create_base_text_units": {},
                            "generate_text_embeddings": {},
                        }
                    }
                ),
                encoding="utf-8",
            )
            (output / "documents.parquet").write_bytes(b"documents")
            (output / "text_units.parquet").write_bytes(b"text units")

            async def workflow(_config, _context):
                return SimpleNamespace(result=None, stop=False)

            workflows = [
                ("load_input_documents", workflow),
                ("create_base_text_units", workflow),
                ("extract_graph", workflow),
                ("generate_text_embeddings", workflow),
            ]
            recovery = GraphRAGRecovery(workspace, output)
            remaining = [
                name
                for name, _ in RecoverablePipeline(
                    FakePipeline(workflows), recovery, output
                ).run()
            ]
            self.assertEqual(remaining, ["extract_graph", "generate_text_embeddings"])

            recovery.persist()
            (output / "text_units.parquet").unlink()
            restarted = GraphRAGRecovery(workspace, output)
            remaining = [
                name
                for name, _ in RecoverablePipeline(
                    FakePipeline(workflows), restarted, output
                ).run()
            ]
            self.assertEqual(
                remaining,
                ["create_base_text_units", "extract_graph", "generate_text_embeddings"],
            )
            self.assertNotIn("create_base_text_units", restarted.completed)

    def test_signature_preserves_concurrency_tuning_but_invalidates_input_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "input").mkdir()
            input_path = workspace / "input" / "wikipedia.jsonl"
            input_path.write_text("{}\n", encoding="utf-8")
            settings = workspace / "settings.yaml"
            settings.write_text("concurrent_requests: 25\ncompletion_models:\n", encoding="utf-8")
            signature = _recovery_signature(workspace, "standard")
            recovery = GraphRAGRecovery(workspace, signature=signature)
            recovery.start("stage")
            recovery.complete("stage")

            settings.write_text("concurrent_requests: 3\ncompletion_models:\n", encoding="utf-8")
            tuned = GraphRAGRecovery(
                workspace,
                signature=_recovery_signature(workspace, "standard"),
            )
            self.assertEqual(tuned.completed, {"stage"})

            input_path.write_text("{\"id\":\"new\"}\n", encoding="utf-8")
            changed = GraphRAGRecovery(
                workspace,
                signature=_recovery_signature(workspace, "standard"),
            )
            self.assertEqual(changed.completed, set())

    def test_both_settings_writers_set_configurable_concurrency(self):
        settings = """completion_models:
  default:
    model: old
embedding_models:
  default:
    model: old
input:
  type: text
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.yaml"
            path.write_text(settings, encoding="utf-8")
            configure_settings(
                path,
                RagConfig(model="new", embedding_model="new", api_base=""),
            )
            self.assertEqual(path.read_text(encoding="utf-8").count("concurrent_requests: 2"), 1)
            self.assertIn("size: 262144", path.read_text(encoding="utf-8"))

            path.write_text(settings, encoding="utf-8")
            configure_standalone_settings(
                path,
                {"model": "new", "embedding_model": "new", "api_base": ""},
            )
            self.assertEqual(path.read_text(encoding="utf-8").count("concurrent_requests: 2"), 1)

            configure_settings(
                path,
                RagConfig(model="new", embedding_model="new", api_base="", concurrent_requests=7, chunk_size=8192),
            )
            self.assertEqual(path.read_text(encoding="utf-8").count("concurrent_requests: 7"), 1)
            self.assertIn("size: 8192", path.read_text(encoding="utf-8"))

            configure_standalone_settings(
                path,
                {"model": "new", "embedding_model": "new", "api_base": "", "concurrent_requests": 5},
            )
            self.assertEqual(path.read_text(encoding="utf-8").count("concurrent_requests: 5"), 1)

            configure_standalone_settings(
                path,
                {"model": "new", "embedding_model": "new", "api_base": "", "chunk_size": 8192},
            )
            self.assertIn("size: 8192", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
