import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wikitron.capabilities import CapabilityStore
from wikitron.config import RagConfig
from wikitron.main_training import MainTrainingStore
from wikitron.publish import _load_passed_run, build_package, publish_package, validate_repo_id


class PublishTests(unittest.TestCase):
    def _database(self, path: Path, agents_policy: str = "") -> int:
        with CapabilityStore(path) as store:
            regression_id = store.start_run(
                capabilities="test-capability-a", baseline_model="base", candidate_model="candidate",
                validator_model="validator", total=1,
            )
            example = {"prompt": "test prompt", "answer": "reference", "ability": "test-capability-a"}
            verdict = {
                "baseline": {"rating": 60, "reason": "base"},
                "candidate": {"rating": 80, "reason": "candidate"},
            }
            store.add_result(regression_id, 0, example, "base answer", "candidate answer", verdict)
            store.finish_run(
                regression_id, "completed", True,
                {"mean": 60, "std_dev": 0}, {"mean": 80, "std_dev": 0}, 60,
            )
        with MainTrainingStore(path) as store:
            run_id = store.start_run(
                question_count=1, baseline_model="base", candidate_model="base",
                validator_model="validator", agents_policy=agents_policy,
                categories=("test-category",),
            )
            item = {"prompt": "question", "answer": "reference", "category": "test-category"}
            store.add_baseline_result(
                run_id, 0, item, "base answer",
                {"rating": 60, "correct": True, "reason": "base", "sources": ["source"]},
            )
            store.add_candidate_result(
                run_id, 0, "candidate answer",
                {"rating": 80, "correct": True, "reason": "candidate", "sources": ["source"]},
                [{"text": "evidence"}],
            )
            store.finish_run(
                run_id, status="completed", passed=True,
                baseline={"mean": 60, "std_dev": 0}, candidate={"mean": 80, "std_dev": 0},
                threshold=60,
            )
            store.update_regression(run_id, {"run_id": regression_id, "threshold": 60, "passed": True})
        return run_id

    def _workspace(self, root: Path) -> Path:
        workspace = root / "rag" / "small"
        workspace.mkdir(parents=True)
        url = "https://example.test/wikipedia.xml.bz2"
        (workspace / "source.json").write_text(json.dumps({"urls": [url], "dump_url": ""}), encoding="utf-8")
        (workspace / "conversion.json").write_text(
            json.dumps({"articles": 1, "signature": [{"url": url, "name": "wikipedia.xml.bz2", "size": 1}]}),
            encoding="utf-8",
        )
        (workspace / "settings.yaml").write_text(
            "completion_models:\n  default:\n    model: old\n    api_key: secret\n"
            "embedding_models:\n  default:\n    model: old-embedding\n"
            "input:\n  type: text\n", encoding="utf-8",
        )
        return workspace

    def _config(self, root: Path) -> RagConfig:
        return RagConfig(
            root=str(root / "rag"), size="small", articles=1, model="new-model",
            embedding_model="new-embedding", concurrent_requests=7,
        )

    def test_package_contains_data_prompts_metrics_and_exact_rag(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "results.sqlite3"
            run_id = self._database(database, agents_policy="Stored AGENTS policy")
            with sqlite3.connect(database) as connection:
                regression_id = connection.execute(
                    "SELECT regression_run_id FROM main_training_runs WHERE id = ?", (run_id,)
                ).fetchone()[0]
                connection.execute(
                    """
                    UPDATE main_training_results SET baseline_duration_seconds = 2,
                        baseline_completion_tokens = 20, candidate_duration_seconds = 4,
                        candidate_completion_tokens = 40, candidate_retrieval_seconds = 1
                    WHERE run_id = ?
                    """,
                    (run_id,),
                )
                connection.execute(
                    """
                    UPDATE capability_results SET candidate_duration_seconds = 3,
                        candidate_completion_tokens = 30, candidate_retrieval_seconds = 0.5
                    WHERE run_id = ?
                    """,
                    (regression_id,),
                )
            adapter = root / "adapter.lora.gguf"
            adapter.write_bytes(b"adapter")
            workspace = self._workspace(root)
            conversion = json.loads((workspace / "conversion.json").read_text())
            conversion["categories"] = ["Test Category A", "Test Category B"]
            (workspace / "conversion.json").write_text(json.dumps(conversion), encoding="utf-8")
            (workspace / "input").mkdir()
            (workspace / "input" / "wikipedia.jsonl").write_text(
                '{"id":"1","title":"Alpha","text":"fact [[Category:Test Category A]]"}\n', encoding="utf-8"
            )
            benchmarks = root / "benchmarks"
            benchmarks.mkdir()
            (benchmarks / "benchmark-results.json").write_text("[]\n", encoding="utf-8")
            (benchmarks / "aa-omniscience.svg").write_text("<svg/>\n", encoding="utf-8")
            result = build_package(
                repo_id="jindra12/WikiTron-Test", adapter_path=adapter, database_path=database,
                output_dir=root / "out", rag_config=self._config(root), rag_workspace=workspace,
                rag_repo_id="jindra12/WikiTron-RAG-Test",
                run_id=run_id, base_model="org/base",
                model_name="jindra12/Custom-WikiTron", input_model="models/custom.gguf",
                benchmark_dir=benchmarks,
            )
            package = Path(result["package_dir"])
            for name in (
                "README.md", "LICENSE", ".gitattributes", "AGENTS.md", "evaluation.json",
                "data/train.jsonl", "data/test.jsonl", "data/regression.jsonl",
                "prompts/training.md", "prompts/testing.md", "rag/install.py", "rag/graphrag_compat.py",
                "rag/item_checkpoints.py", "rag/progress.py", "rag/manifest.json",
            ):
                self.assertTrue((package / name).is_file(), name)
            self.assertEqual((package / adapter.name).read_bytes(), b"adapter")
            card = (package / "README.md").read_text(encoding="utf-8")
            self.assertIn("60.00", card)
            self.assertIn("80.00", card)
            self.assertIn("data/train.jsonl", card)
            self.assertIn("data/test.jsonl", card)
            self.assertIn('base_model: "org/base"', card)
            self.assertIn("# jindra12/Custom-WikiTron", card)
            self.assertIn("models/custom.gguf", card)
            self.assertEqual((package / "AGENTS.md").read_text().strip(), "Stored AGENTS policy")
            self.assertTrue((package / "benchmarks/benchmark-results.json").is_file())
            self.assertTrue((package / "benchmarks/aa-omniscience.svg").is_file())
            manifest = json.loads((package / "package-manifest.json").read_text())
            self.assertEqual(manifest["model_name"], "jindra12/Custom-WikiTron")
            self.assertEqual(manifest["input_model"], "models/custom.gguf")
            self.assertIn("Speed measurements", card)
            self.assertEqual(manifest["speed"]["baseline"]["mean_seconds_per_prompt"], 2.0)
            self.assertEqual(manifest["speed"]["agents_rag"]["tokens_per_second"], 10.0)
            self.assertEqual(manifest["speed"]["lora"]["tokens_per_second"], 10.0)
            training = json.loads((package / "data/train.jsonl").read_text().splitlines()[0])
            self.assertIn("Previous answer", training["messages"][1]["content"])
            self.assertEqual(training["messages"][-1]["content"], "candidate answer")
            testing = json.loads((package / "data/test.jsonl").read_text().splitlines()[0])
            self.assertEqual(testing["baseline_rating"], 60)
            self.assertEqual(testing["candidate_rating"], 80)
            manifest = json.loads((package / "rag/manifest.json").read_text())
            self.assertEqual(manifest["config"]["concurrent_requests"], 7)
            self.assertEqual(manifest["config"]["chunk_size"], 262144)
            self.assertEqual(manifest["sources"]["urls"], ["https://example.test/wikipedia.xml.bz2"])
            self.assertNotIn("secret", (package / "rag/settings.yaml").read_text())
            categories = json.loads((package / "categories.json").read_text())
            self.assertEqual(categories["training_categories"], ["test-category"])
            rag_package = Path(result["rag_package_dir"])
            self.assertTrue((rag_package / "input/wikipedia.jsonl").is_file())
            self.assertTrue((rag_package / "requirements.txt").is_file())
            self.assertIn("Test Category A", (rag_package / "README.md").read_text())
            rag_categories = json.loads((rag_package / "categories.json").read_text())
            self.assertEqual(rag_categories["training_categories"], ["test-category"])
            self.assertEqual(rag_categories["rag_categories"], ["Test Category A", "Test Category B"])
            rag_manifest = json.loads((rag_package / "manifest.json").read_text())
            self.assertEqual(rag_manifest["included_file"], "input/wikipedia.jsonl")
            rebuilt = root / "rag-rebuilt"
            subprocess.run(
                [sys.executable, str(rag_package / "install.py"), "--workspace", str(rebuilt), "--skip-index"],
                check=True, capture_output=True, text=True,
            )
            self.assertTrue((rebuilt / "input/wikipedia.jsonl").is_file())

    def test_included_rag_file_runs_standalone_installer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "results.sqlite3"
            run_id = self._database(database)
            adapter = root / "adapter.lora.gguf"
            adapter.write_bytes(b"adapter")
            workspace = self._workspace(root)
            rag_file = root / "wikipedia.jsonl"
            rag_file.write_text('{"id":"1","title":"Alpha","text":"fact"}\n', encoding="utf-8")
            result = build_package(
                repo_id="jindra12/WikiTron-Included", adapter_path=adapter, database_path=database,
                output_dir=root / "out", rag_config=self._config(root), rag_workspace=workspace,
                rag_file=rag_file, run_id=run_id, agents_policy="Doubt everything",
            )
            package = Path(result["package_dir"])
            self.assertTrue((package / "rag/input/wikipedia.jsonl").is_file())
            rebuilt = root / "rebuilt"
            subprocess.run(
                [sys.executable, str(package / "rag/install.py"), "--workspace", str(rebuilt), "--skip-index"],
                check=True, capture_output=True, text=True,
            )
            self.assertTrue((rebuilt / "input/wikipedia.jsonl").is_file())
            self.assertTrue((rebuilt / "install.json").is_file())

    def test_passed_run_requires_complete_results(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            run_id = self._database(database)
            with sqlite3.connect(database) as connection:
                connection.execute(
                    "DELETE FROM main_training_results WHERE run_id = ? AND prompt_index = 0",
                    (run_id,),
                )
            with self.assertRaisesRegex(ValueError, "incomplete main-training results"):
                _load_passed_run(database, run_id)

    def test_repo_id_and_upload_command(self):
        with self.assertRaises(ValueError):
            validate_repo_id("not-a-namespace-repo")
        with patch("wikitron.publish.build_package", return_value={
            "package_dir": Path("/tmp/package"), "repo_id": "org/model", "run_id": 1,
        }), patch("wikitron.publish.shutil.which", return_value="/usr/bin/hf"), patch(
            "wikitron.publish.subprocess.run"
        ) as run:
            result = publish_package(repo_id="org/model", upload=True)
            self.assertTrue(result["uploaded"])
            self.assertEqual(run.call_args.args[0][:3], ["/usr/bin/hf", "upload", "org/model"])

    def test_rag_dataset_upload_command(self):
        with patch("wikitron.publish.build_package", return_value={
            "package_dir": Path("/tmp/package"), "repo_id": "org/model", "run_id": 1,
            "rag_package_dir": Path("/tmp/rag"), "rag_repo_id": "org/rag",
        }), patch("wikitron.publish.shutil.which", return_value="/usr/bin/hf"), patch(
            "wikitron.publish.subprocess.run"
        ) as run:
            result = publish_package(repo_id="org/model", upload=True, private=True)
            self.assertTrue(result["rag_uploaded"])
            self.assertEqual(run.call_count, 2)
            command = run.call_args_list[1].args[0]
            self.assertEqual(command[:4], ["/usr/bin/hf", "upload", "org/rag", "/tmp/rag"])
            self.assertIn("dataset", command)
            self.assertIn("--private", command)


if __name__ == "__main__":
    unittest.main()
