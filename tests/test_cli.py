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
        with patch("wikitron.cli.initialize_rag", return_value=result) as initialize:
            self.assertEqual(main(["init-rag", "--size", "medium", "--articles", "2", "--skip-index"]), 0)
        config = initialize.call_args.args[0]
        self.assertEqual(config.size, "medium")
        self.assertEqual(config.articles, 2)
        self.assertTrue(initialize.call_args.kwargs["skip_index"])


if __name__ == "__main__":
    unittest.main()
