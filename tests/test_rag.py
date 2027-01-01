import bz2
import json
import tempfile
import os
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wikitron.config import RagConfig
from wikitron.graphrag_compat import _drop_flat_raw_data
from wikitron.rag import _run_graphrag, configure_settings, convert_dump, initialize_rag


XML = """<mediawiki>
  <page><title>Alpha</title><id>1</id><revision><text>Alpha fact text.</text></revision></page>
  <page><title>Beta</title><id>2</id><revision><text>Beta fact text.</text></revision></page>
</mediawiki>"""


class RagTests(unittest.TestCase):
    def _dump(self, directory: str) -> Path:
        path = Path(directory) / "wikipedia.xml.bz2"
        with bz2.open(path, "wt", encoding="utf-8") as stream:
            stream.write(XML)
        return path

    def test_convert_dump_limits_articles(self):
        with tempfile.TemporaryDirectory() as directory:
            dump = self._dump(directory)
            output = Path(directory) / "input" / "wikipedia.jsonl"
            self.assertEqual(convert_dump([dump], output, max_articles=1), 1)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(rows, [{"id": "1", "title": "Alpha", "text": "Alpha fact text."}])

    def test_convert_dump_escapes_unicode_line_separators(self):
        with tempfile.TemporaryDirectory() as directory:
            dump = Path(directory) / "wikipedia.xml.bz2"
            with bz2.open(dump, "wt", encoding="utf-8") as stream:
                stream.write(XML.replace("Alpha fact text.", "Alpha" + chr(0x85) + "fact" + chr(0x2028) + "text."))
            output = Path(directory) / "input" / "wikipedia.jsonl"
            self.assertEqual(convert_dump([dump], output), 2)
            text = output.read_text(encoding="utf-8")
            self.assertIn("\\u0085", text)
            self.assertIn("\\u2028", text)
            self.assertEqual(len(text.splitlines()), 2)
            self.assertEqual(json.loads(text.splitlines()[0])["text"], "Alpha" + chr(0x85) + "fact" + chr(0x2028) + "text.")

    def test_flat_graphrag_documents_do_not_keep_nested_raw_data(self):
        flat = SimpleNamespace(raw_data={"id": "1", "title": "Alpha", "text": "fact"})
        extra = SimpleNamespace(raw_data={"id": "2", "title": "Beta", "text": "fact", "extra": "kept"})
        _drop_flat_raw_data([flat, extra])
        self.assertIsNone(flat.raw_data)
        self.assertEqual(extra.raw_data["extra"], "kept")

    def test_initialize_rag_reuses_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            dump = self._dump(directory)
            config = RagConfig(root=str(Path(directory) / "rag"), dump_url=dump.as_uri(), articles=1)
            first = initialize_rag(config, skip_index=True)
            second = initialize_rag(config, skip_index=True)
            self.assertEqual(first["downloaded"], 1)
            self.assertTrue(first["converted"])
            self.assertEqual(second["downloaded"], 0)
            self.assertFalse(second["converted"])
            self.assertEqual(second["articles"], 1)

    def test_index_reuse_and_article_limit_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            dump = self._dump(directory)
            config = RagConfig(root=str(Path(directory) / "rag"), dump_url=dump.as_uri(), articles=1)

            def fake_graphrag(workspace, _config, command):
                if command == "init":
                    (workspace / "settings.yaml").write_text(
                        "completion_models:\n  default_completion_model:\n    model: old\n"
                        "embedding_models:\n  default_embedding_model:\n    model: old\n"
                        "input:\n  type: text\n"
                    )
                else:
                    output = workspace / "output"
                    output.mkdir(exist_ok=True)
                    (output / "index.parquet").write_text("index")

            with patch("wikitron.rag._run_graphrag", side_effect=fake_graphrag) as run:
                first = initialize_rag(config)
                second = initialize_rag(config)
                self.assertTrue(first["indexed"])
                self.assertFalse(second["indexed"])
                third = initialize_rag(replace(config, articles=2))
                self.assertTrue(third["indexed"])
                self.assertEqual(third["articles"], 2)
                fourth = initialize_rag(replace(config, articles=2, embedding_batch_size=8))
                self.assertTrue(fourth["indexed"])
                self.assertEqual(run.call_count, 4)

    def test_graphrag_receives_validator_key(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "wikitron.rag.read_env_file", return_value={"TEST_VALIDATOR_KEY": "secret"}
        ), patch("wikitron.rag.run_command") as run, patch.dict(os.environ, {}, clear=False):
            workspace = Path(directory)
            _run_graphrag(workspace, RagConfig(api_key_env="TEST_VALIDATOR_KEY"), "index")
            self.assertEqual(os.environ["GRAPHRAG_API_KEY"], "secret")
            self.assertIn("GRAPHRAG_API_KEY=secret", (workspace / ".env").read_text())
            self.assertEqual(run.call_args.kwargs["env"]["GRAPHRAG_API_KEY"], "secret")

    def test_configure_settings(self):
        settings = """completion_models:
  default_completion_model:
    model_provider: openai
    model: old-model
    api_key: ${GRAPHRAG_API_KEY}
embedding_models:
  default_embedding_model:
    model_provider: openai
    model: old-embedding
    api_key: ${GRAPHRAG_API_KEY}
input:
  type: text
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.yaml"
            path.write_text(settings)
            configure_settings(path, RagConfig(model="new-model", embedding_model="new-embedding", api_base="http://localhost:8000/v1"))
            text = path.read_text()
            self.assertIn("model: new-model", text)
            self.assertIn("model: new-embedding", text)
            self.assertIn("type: jsonl", text)
            self.assertIn("title_column: title", text)
            self.assertEqual(text.count("api_base: http://localhost:8000/v1"), 2)
            configure_settings(path, RagConfig())
            self.assertNotIn("api_base:", path.read_text())


if __name__ == "__main__":
    unittest.main()
