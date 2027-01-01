import bz2
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from wikitron.cli import build_parser
from wikitron.config import RagConfig
from wikitron.corpus_planner import CostModel, chunk_count, plan_corpus
from wikitron.rag import initialize_rag


XML = """<mediawiki>
  <page><title>Alpha</title><id>1</id><ns>0</ns><revision><text>Alpha [[Category:Test Category C]] [[Category:Test Category A]].</text></revision></page>
  <page><title>Beta</title><id>2</id><ns>0</ns><revision><text>Beta [[Category:Test Category C]].</text></revision></page>
  <page><title>Gamma</title><id>3</id><ns>0</ns><revision><text>Gamma [[Category:Test Category B]].</text></revision></page>
  <page><title>Category:Test Category C</title><id>4</id><ns>14</ns><revision><text>Category page [[Category:Test Category C]].</text></revision></page>
  <page><title>Alpha duplicate</title><id>1</id><ns>0</ns><revision><text>Duplicate [[Category:Test Category C]].</text></revision></page>
</mediawiki>
"""


class WhitespaceTokenizer:
    def encode(self, text):
        return text.split()


class CorpusPlannerTests(unittest.TestCase):
    def _dump(self, directory):
        path = Path(directory) / "wikipedia.xml.bz2"
        with bz2.open(path, "wt", encoding="utf-8") as stream:
            stream.write(XML)
        return path

    def test_chunk_count_and_budgeted_union(self):
        self.assertEqual(chunk_count(0, 10, 2), 0)
        self.assertEqual(chunk_count(10, 10, 2), 1)
        self.assertEqual(chunk_count(11, 10, 2), 2)
        with tempfile.TemporaryDirectory() as directory:
            dump = self._dump(directory)
            config = RagConfig(
                chunk_size=10,
                chunk_overlap=2,
                rag_time_budget_hours=2 / 3600,
                concurrent_requests=1,
                embedding_batch_size=1,
            )
            model = CostModel(
                conversion_seconds_per_article=1,
                embedding_seconds_per_chunk=0,
                extraction_seconds_per_token=0,
                community_seconds_per_chunk=0,
            )
            plan = plan_corpus(
                [dump],
                config=config,
                categories=("Test Category C", "Test Category A"),
                output_path=Path(directory) / "plan.json",
                cost_model=model,
                tokenizer=WhitespaceTokenizer(),
            )
            self.assertEqual(plan.article_ids, ("1", "2"))
            self.assertEqual(plan.articles, 2)
            self.assertEqual(plan.candidate_articles, 2)
            self.assertEqual(plan.duplicate_articles, 1)
            self.assertEqual(plan.uncovered_categories, ())
            saved = json.loads((Path(directory) / "plan.json").read_text())
            self.assertEqual(saved["articles"], 2)

    def test_initialize_rag_reuses_and_invalidates_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dump = self._dump(directory)
            workspace = root / "rag" / "small"
            workspace.mkdir(parents=True)
            (workspace / "cost_profile.json").write_text(json.dumps({
                "conversion_seconds_per_article": 1,
                "embedding_seconds_per_chunk": 0,
                "extraction_seconds_per_token": 0,
                "community_seconds_per_chunk": 0,
            }))
            config = RagConfig(
                root=str(root / "rag"),
                dump_url=dump.as_uri(),
                category="Test Category C,Test Category A",
                chunk_size=10,
                chunk_overlap=2,
                rag_time_budget_hours=1 / 3600,
                concurrent_requests=1,
                embedding_batch_size=1,
            )
            first = initialize_rag(config, skip_index=True, validator_client=object())
            self.assertEqual(first["articles"], 1)
            self.assertTrue(first["converted"])
            self.assertIsNotNone(first["corpus_plan"])
            second = initialize_rag(config, skip_index=True, validator_client=object())
            self.assertEqual(second["articles"], 1)
            self.assertFalse(second["converted"])
            (workspace / "corpus_plan.json").unlink()
            rebuilt = initialize_rag(config, skip_index=True, validator_client=object())
            self.assertTrue(rebuilt["converted"])
            self.assertIsNotNone(rebuilt["corpus_plan"])
            third = initialize_rag(
                replace(config, rag_time_budget_hours=2 / 3600),
                skip_index=True,
                validator_client=object(),
            )
            self.assertEqual(third["articles"], 2)
            self.assertTrue(third["converted"])

    def test_budget_default_and_cli_override(self):
        self.assertEqual(RagConfig().rag_time_budget_hours, 24)
        args = build_parser().parse_args([
            "init-rag", "--rag-time-budget-hours", "12.5",
        ])
        self.assertEqual(args.rag_time_budget_hours, 12.5)
        with self.assertRaises(ValueError):
            RagConfig(rag_time_budget_hours=-1).validate()

    def test_jsonl_plan_is_used_by_conversion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "rag" / "small"
            downloads = workspace / "downloads"
            downloads.mkdir(parents=True)
            source = downloads / "wikipedia.jsonl"
            rows = [
                {"id": "1", "title": "Alpha", "text": "Alpha [[Category:Test Category C]]", "ns": 0},
                {"id": "2", "title": "Beta", "text": "Beta [[Category:Test Category A]]", "ns": 0},
                {"id": "1", "title": "Duplicate", "text": "Duplicate [[Category:Test Category C]]", "ns": 0},
            ]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            (workspace / "cost_profile.json").write_text(json.dumps({
                "conversion_seconds_per_article": 0,
                "embedding_seconds_per_chunk": 0,
                "extraction_seconds_per_token": 0,
                "community_seconds_per_chunk": 0,
            }), encoding="utf-8")
            config = RagConfig(
                root=str(root / "rag"),
                dump_url=source.as_uri(),
                category="Test Category C",
                chunk_size=10,
                chunk_overlap=2,
                rag_time_budget_hours=1,
                concurrent_requests=1,
                embedding_batch_size=1,
            )
            result = initialize_rag(
                config,
                skip_download=True,
                skip_index=True,
                validator_client=object(),
            )
            self.assertEqual(result["articles"], 1)
            self.assertEqual(result["corpus_plan"]["article_ids"], ["1"])
            output = workspace / "input" / "wikipedia.jsonl"
            converted = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([row["id"] for row in converted], ["1"])


if __name__ == "__main__":
    unittest.main()
