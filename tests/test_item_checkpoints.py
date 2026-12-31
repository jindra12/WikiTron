import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from wikitron.graphrag_compat import GraphRAGRecovery, RecoverablePipeline
from wikitron.item_checkpoints import (
    ItemCheckpointStore,
    current_item_checkpoint_store,
    install_item_checkpoint_compat,
    item_checkpoint_context,
)


class FakeModel:
    def __init__(self, content: str = "<|COMPLETE|>", fail: bool = False):
        self.content = content
        self.fail = fail
        self.calls = 0

    async def completion_async(self, messages):
        self.calls += 1
        if self.fail:
            raise RuntimeError("temporary failure")
        return SimpleNamespace(content=self.content)


class ItemCheckpointTests(unittest.TestCase):
    def test_store_round_trip_and_signature_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "items.sqlite3"
            entities = pd.DataFrame([
                {"title": "ALPHA", "type": "ORGANIZATION", "description": "Alpha", "source_id": "unit-1"}
            ])
            relationships = pd.DataFrame([
                {"source": "ALPHA", "target": "BETA", "description": "Related", "source_id": "unit-1", "weight": 1.0}
            ])
            with ItemCheckpointStore(path, "one") as store:
                store.save("unit-1", entities, relationships)
                self.assertEqual(store.count(), 1)
            with ItemCheckpointStore(path, "one") as store:
                loaded_entities, loaded_relationships = store.load("unit-1")
                self.assertEqual(loaded_entities.iloc[0]["title"], "ALPHA")
                self.assertEqual(loaded_relationships.iloc[0]["target"], "BETA")
            with ItemCheckpointStore(path, "two") as store:
                self.assertEqual(store.count(), 0)
                self.assertIsNone(store.load("unit-1"))

    def test_extraction_wrapper_reuses_saved_item(self):
        from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor

        install_item_checkpoint_compat()
        content = (
            '("entity"<|>ALPHA<|>ORGANIZATION<|>Alpha description)##'
            '("relationship"<|>ALPHA<|>BETA<|>Related<|>1)<|COMPLETE|>'
        )
        with tempfile.TemporaryDirectory() as directory:
            with ItemCheckpointStore(Path(directory) / "items.sqlite3", "sig") as store, item_checkpoint_context(store):
                model = FakeModel(content)
                extractor = GraphExtractor(model, "{input_text}", max_gleanings=0)
                asyncio.run(extractor("Alpha text", ["ORGANIZATION"], "unit-1"))
                _, relationships = asyncio.run(extractor("Alpha text", ["ORGANIZATION"], "unit-1"))
                self.assertEqual(model.calls, 1)
                self.assertEqual(store.count(), 1)
                self.assertEqual(relationships.iloc[0]["target"], "BETA")

    def test_recoverable_pipeline_scopes_item_store(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            recovery = GraphRAGRecovery(workspace, signature="sig")
            pipeline = RecoverablePipeline(SimpleNamespace(), recovery)

            async def workflow(_config, _context):
                store = current_item_checkpoint_store()
                self.assertIsNotNone(store)
                store.save("unit-1", pd.DataFrame(), pd.DataFrame())
                return "done"

            run = pipeline._recovering("extract_graph", workflow)
            self.assertEqual(asyncio.run(run(None, SimpleNamespace())), "done")
            self.assertIn("extract_graph", recovery.completed)
            with ItemCheckpointStore(workspace / "item_checkpoints.sqlite3", "sig") as store:
                self.assertEqual(store.count(), 1)

    def test_failed_extraction_is_not_checkpointed(self):
        from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor

        install_item_checkpoint_compat()
        with tempfile.TemporaryDirectory() as directory:
            with ItemCheckpointStore(Path(directory) / "items.sqlite3", "sig") as store, item_checkpoint_context(store):
                model = FakeModel(fail=True)
                extractor = GraphExtractor(model, "{input_text}", max_gleanings=0)
                asyncio.run(extractor("Alpha text", ["ORGANIZATION"], "unit-1"))
                self.assertEqual(store.count(), 0)


if __name__ == "__main__":
    unittest.main()
