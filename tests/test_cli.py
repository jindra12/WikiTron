import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wikitron.cli import _write_evaluation, build_parser, main, make_verifier
from wikitron.config import Settings
from wikitron.verifiers import ChatVerifier, CommandVerifier


class CliTests(unittest.TestCase):
    def test_parser_and_evaluation_writer(self):
        args = build_parser().parse_args(["evaluate", "--input", "input.jsonl"])
        self.assertEqual(args.command, "evaluate")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "evaluation.json"
            _write_evaluation(path, [{"correct": True}])
            self.assertIn("correct", path.read_text())

    def test_verifier_selection(self):
        self.assertIsInstance(make_verifier(Settings()), ChatVerifier)
        self.assertIsInstance(make_verifier(Settings(verifier_command="verifier")), CommandVerifier)

    def test_generate_command(self):
        datasets = {"regression": [], "training": [], "final_validation": []}
        with tempfile.TemporaryDirectory() as directory, patch("wikitron.cli.generate_datasets", return_value=datasets):
            self.assertEqual(main(["generate", "--output-dir", directory]), 0)
            self.assertTrue((Path(directory) / "train.jsonl").exists())

    def test_train_command(self):
        with patch("wikitron.cli.train", return_value=Path("adapter.lora.gguf")):
            self.assertEqual(main(["train"]), 0)

    def test_evaluate_command(self):
        with tempfile.TemporaryDirectory() as directory, patch("wikitron.cli.read_jsonl", return_value=[]), patch("wikitron.cli.evaluate_dataset", return_value=[]):
            output = Path(directory) / "evaluation.json"
            self.assertEqual(main(["evaluate", "--input", "input.jsonl", "--output", str(output), "--no-retriever"]), 0)
            self.assertTrue(output.exists())

    def test_run_command_and_error(self):
        datasets = {"regression": [], "training": [], "final_validation": []}
        with tempfile.TemporaryDirectory() as directory, patch("wikitron.cli.generate_datasets", return_value=datasets), patch("wikitron.cli.train", return_value=Path("adapter")), patch("wikitron.cli.evaluate_dataset", return_value=[]):
            self.assertEqual(main(["run", "--output-dir", directory, "--evaluation-output", str(Path(directory) / "eval.json"), "--no-retriever"]), 0)
        with patch("wikitron.cli.generate_datasets", side_effect=ValueError("bad")):
            self.assertEqual(main(["generate"]), 1)

    def test_init_rag_command(self):
        result = {"workspace": Path("rag/medium"), "articles": 2, "downloaded": 0, "converted": True, "indexed": False}
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.toml"
            config_path.write_text(
                "[verifier]\n"
                "url = \"http://127.0.0.1:10110/v1\"\n"
                "model = \"chonk\"\n"
                "api_key_env = \"WIKITRON_VALIDATOR_API_KEY\"\n",
                encoding="utf-8",
            )
            with patch("wikitron.cli.initialize_rag", return_value=result) as initialize:
                self.assertEqual(main([
                    "--config", str(config_path), "init-rag", "--size", "medium",
                    "--articles", "2", "--concurrent-requests", "7", "--chunk-size", "256k", "--skip-index",
                    "--no-unobtrusive", "--unobtrusive-router-url", "http://router.test",
                    "--unobtrusive-yield-seconds", "12", "--unobtrusive-poll-seconds", "1",
                ]), 0)
            config = initialize.call_args.args[0]
            self.assertEqual(config.size, "medium")
            self.assertEqual(config.articles, 2)
            self.assertEqual(config.concurrent_requests, 7)
            self.assertEqual(config.chunk_size, 262144)
            self.assertFalse(config.unobtrusive)
            self.assertEqual(config.unobtrusive_router_url, "http://router.test")
            self.assertEqual(config.unobtrusive_yield_seconds, 12)
            self.assertEqual(config.unobtrusive_poll_seconds, 1)
            self.assertEqual(config.api_base, "http://127.0.0.1:10110/v1")
            self.assertEqual(config.model, "chonk")
            self.assertEqual(config.api_key_env, "WIKITRON_VALIDATOR_API_KEY")
            self.assertTrue(initialize.call_args.kwargs["skip_index"])

    def test_train_command_accepts_input_model(self):
        with patch("wikitron.cli.train", return_value=Path("adapter.lora.gguf")) as trainer:
            self.assertEqual(main(["train", "--input-model", "models/other.gguf"]), 0)
        self.assertEqual(trainer.call_args.args[0].model_path, "models/other.gguf")

    def test_prepublish_command_passes_model_parameters(self):
        result = {"results_path": "artifacts/prepublish/benchmark-results.json", "graphs": []}
        with patch("wikitron.cli.run_prepublish", return_value=result) as workflow, patch(
            "wikitron.cli.make_validator_client", return_value=object()
        ), patch("builtins.print"):
            status = main([
                "prepublish", "--model-name", "jindra12/Test-Model",
                "--input-model", "models/test.gguf", "--benchmark", "aa",
                "--aa-command", "harness {model_name}",
            ])
        self.assertEqual(status, 0)
        self.assertEqual(workflow.call_args.kwargs["model_name"], "jindra12/Test-Model")
        self.assertEqual(workflow.call_args.kwargs["input_model"], "models/test.gguf")
        self.assertEqual(workflow.call_args.kwargs["benchmarks"], ["aa"])

    def test_main_train_command_overrides_question_count(self):
        result = {
            "run_id": 1,
            "baseline": {"mean": 65, "std_dev": 2},
            "candidate": {"mean": 70, "std_dev": 1},
            "improvement_threshold": 70,
            "improvement_passed": True,
            "regression": None,
            "passed": True,
            "database": "results.sqlite3",
        }
        with patch("wikitron.cli.make_validator_client", return_value=object()), patch(
            "wikitron.cli.run_main_training", return_value=result
        ) as workflow, patch("builtins.print"):
            status = main(["main-train", "--questions", "2", "--skip-training"])
        self.assertEqual(status, 0)
        self.assertEqual(workflow.call_args.args[4].question_count, 2)
        self.assertIsNone(workflow.call_args.kwargs["training_config"])


if __name__ == "__main__":
    unittest.main()
