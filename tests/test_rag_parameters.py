import bz2
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from wikitron.cli import build_parser
from wikitron.config import RagConfig
from wikitron.rag import configure_settings, convert_dump, initialize_rag
from wikitron.rag_categories import (
    load_run_categories,
    load_weak_areas,
    parse_category_selection,
    resolve_training_categories,
    select_categories,
)
from wikitron.rag_installer import configure_settings as configure_standalone_settings


class Validator:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.response


class RagParameterTests(unittest.TestCase):
    def test_defaults_validation_and_cli_options(self):
        config = RagConfig()
        self.assertEqual(config.category, "auto")
        self.assertEqual(config.category_count, 3)
        self.assertEqual(config.chunk_size, 262144)
        self.assertEqual(config.embedding_batch_size, 4)
        self.assertEqual(config.max_gleanings, 0)
        for values in (
            {"category_count": 0},
            {"embedding_batch_size": 0},
            {"max_gleanings": -1},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                RagConfig(**values).validate()
        args = build_parser().parse_args([
            "init-rag", "--category", "Test Category A,Test Category B", "--category-count", "2",
            "--chunk-size", "128k", "--embedding-batch-size", "8", "--max-gleanings", "2",
        ])
        self.assertEqual(args.category, "Test Category A,Test Category B")
        self.assertEqual(args.category_count, 2)
        self.assertEqual(args.chunk_size, 131072)
        self.assertEqual(args.embedding_batch_size, 8)
        self.assertEqual(args.max_gleanings, 2)

    def test_category_filtering_uses_wikitext_category_links(self):
        xml = """<mediawiki>
          <page><title>Alpha</title><id>1</id><revision><text>Alpha [[Category:Test Category A]].</text></revision></page>
          <page><title>Beta</title><id>2</id><revision><text>Beta [[Category:Test Category B]].</text></revision></page>
          <page><title>Gamma</title><id>3</id><revision><text>Uncategorized.</text></revision></page>
        </mediawiki>"""
        with tempfile.TemporaryDirectory() as directory:
            dump = Path(directory) / "wikipedia.xml.bz2"
            with bz2.open(dump, "wt", encoding="utf-8") as stream:
                stream.write(xml)
            output = Path(directory) / "input.jsonl"
            self.assertEqual(convert_dump([dump], output, categories=("test category a",)), 1)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([row["title"] for row in rows], ["Alpha"])

    def test_validator_selects_exact_categories_from_weak_areas(self):
        client = Validator(json.dumps({"categories": ["Category:Test Category A", "Test Category B"]}))
        selected = select_categories(
            client, 2, "unused.sqlite3", model_name="weak-model", weak_areas=["test-category-a"]
        )
        self.assertEqual(selected, ("Test Category A", "Test Category B"))
        messages, kwargs = client.calls[0]
        self.assertIn("weak-model", messages[-1]["content"])
        self.assertIn("test-category-a", messages[-1]["content"])
        self.assertIn("do not restrict the selection to a predefined list", messages[-1]["content"])
        self.assertNotIn("Suggested categories are:", messages[-1]["content"])
        self.assertIsNone(kwargs["max_tokens"])
        with self.assertRaises(ValueError):
            parse_category_selection(json.dumps({"categories": ["Test Category A", "test category a"]}), 2)

    def test_category_selection_requires_weak_areas(self):
        client = Validator(json.dumps({"categories": ["Test Category A"]}))
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            with self.assertRaisesRegex(ValueError, "weak areas"):
                select_categories(client, 1, database)
        self.assertEqual(client.calls, [])

    def test_auto_selection_prefers_saved_weaknesses(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            with sqlite3.connect(database) as connection:
                connection.executescript("""
                    CREATE TABLE main_training_runs (id INTEGER PRIMARY KEY, status TEXT);
                    CREATE TABLE main_training_results (run_id INTEGER, category TEXT, baseline_rating REAL);
                    INSERT INTO main_training_runs VALUES (1, 'completed');
                    INSERT INTO main_training_results VALUES (1, 'test-category', 10);
                """)
            client = Validator(json.dumps({"categories": ["Test Category"]}))
            select_categories(client, 1, database, weak_areas=["fallback-area"])
            prompt = client.calls[0][0][-1]["content"]
            self.assertIn("test-category", prompt)
            self.assertNotIn("fallback-area", prompt)

    def test_weak_areas_come_from_latest_completed_run(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            with sqlite3.connect(database) as connection:
                connection.executescript("""
                    CREATE TABLE main_training_runs (id INTEGER PRIMARY KEY, status TEXT);
                    CREATE TABLE main_training_results (
                        run_id INTEGER, category TEXT, baseline_rating REAL
                    );
                    INSERT INTO main_training_runs VALUES (1, 'completed'), (2, 'completed');
                    INSERT INTO main_training_results VALUES
                        (1, 'test-category-a', 90), (1, 'test-category-b', 20),
                        (2, 'test-category', 10), (2, 'test-category-a', 80);
                """)
            self.assertEqual(load_weak_areas(database), ["test-category", "test-category-a"])

    def test_initialize_rag_persists_validator_selected_categories(self):
        xml = """<mediawiki>
          <page><title>Alpha</title><id>1</id><revision><text>Alpha [[Category:Test Category A]].</text></revision></page>
          <page><title>Beta</title><id>2</id><revision><text>Beta [[Category:Test Category B]].</text></revision></page>
          <page><title>Gamma</title><id>3</id><revision><text>Gamma [[Category:Test Category]].</text></revision></page>
        </mediawiki>"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dump = root / "wikipedia.xml.bz2"
            with bz2.open(dump, "wt", encoding="utf-8") as stream:
                stream.write(xml)
            client = Validator(json.dumps({"categories": ["Test Category A", "Test Category"]}))
            database = root / "results.sqlite3"
            with sqlite3.connect(database) as connection:
                connection.executescript("""
                    CREATE TABLE capability_runs (id INTEGER PRIMARY KEY, status TEXT);
                    CREATE TABLE capability_results (run_id INTEGER, ability TEXT, baseline_rating REAL);
                    INSERT INTO capability_runs VALUES (1, 'completed');
                    INSERT INTO capability_results VALUES (1, 'test-category-a', 10);
                """)
            config = RagConfig(
                root=str(root / "rag"), dump_url=dump.as_uri(), category="auto", category_count=2,
            )
            result = initialize_rag(
                config, skip_index=True, validator_client=client, category_database=database
            )
            self.assertEqual(result["categories"], ["Test Category A", "Test Category"])
            workspace = Path(result["workspace"])
            rows = [json.loads(line) for line in (workspace / "input/wikipedia.jsonl").read_text().splitlines()]
            self.assertEqual([row["title"] for row in rows], ["Alpha", "Gamma"])
            marker = json.loads((workspace / "conversion.json").read_text())
            self.assertEqual(marker["categories"], ["Test Category A", "Test Category"])

    def test_auto_training_reuses_saved_rag_categories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "rag" / "small"
            workspace.mkdir(parents=True)
            (workspace / "conversion.json").write_text(json.dumps({
                "category": "auto", "category_count": 2,
                "categories": ["Test Category A", "Test Category B"],
            }), encoding="utf-8")
            client = Validator("not used")
            categories, source = resolve_training_categories(
                RagConfig(root=str(root / "rag"), size="small", category="auto", category_count=2),
                validator_client=client,
                database_path=root / "results.sqlite3",
                model_name="tested-model",
            )
            self.assertEqual(categories, ("Test Category A", "Test Category B"))
            self.assertEqual(source, "saved")
            self.assertEqual(client.calls, [])

    def test_unconstrained_run_does_not_fall_back_to_question_categories(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            with sqlite3.connect(database) as connection:
                connection.executescript("""
                    CREATE TABLE main_training_runs (id INTEGER PRIMARY KEY, status TEXT, categories TEXT);
                    CREATE TABLE main_training_results (run_id INTEGER, category TEXT);
                    INSERT INTO main_training_runs VALUES (1, 'completed', '[]');
                    INSERT INTO main_training_results VALUES (1, 'Test Category A');
                """)
            self.assertEqual(load_run_categories(database, 1), ())

    def test_both_settings_writers_apply_extraction_and_embedding_parameters(self):
        settings = """completion_models:
  default:
    model: old
embedding_models:
  default:
    model: old
input:
  type: text
chunking:
  size: 1200
embed_text:
  batch_size: 16
extract_graph:
  max_gleanings: 1
extract_claims:
  max_gleanings: 1
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.yaml"
            path.write_text(settings, encoding="utf-8")
            configure_settings(path, RagConfig(
                model="new", embedding_model="new-embedding", chunk_size=8192,
                embedding_batch_size=7, max_gleanings=2,
            ))
            text = path.read_text(encoding="utf-8")
            self.assertIn("size: 8192", text)
            self.assertIn("batch_size: 7", text)
            self.assertEqual(text.count("max_gleanings: 2"), 2)
            path.write_text(settings, encoding="utf-8")
            configure_standalone_settings(path, {
                "model": "new", "embedding_model": "new-embedding", "chunk_size": 8192,
                "embedding_batch_size": 7, "max_gleanings": 2,
            })
            text = path.read_text(encoding="utf-8")
            self.assertIn("size: 8192", text)
            self.assertIn("batch_size: 7", text)
            self.assertEqual(text.count("max_gleanings: 2"), 2)


if __name__ == "__main__":
    unittest.main()
