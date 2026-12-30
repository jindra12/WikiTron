import io
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from wikitron.cli import main
from wikitron.model_input import ModelInputError, ModelInputResult, resolve_model_input
from wikitron.resources import ResourceLimits


class ModelInputTests(unittest.TestCase):
    def test_local_gguf_gets_header_and_hello_world_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.gguf"
            model.write_bytes(b"GGUF\x03\x00" + b"\x00" * 16)
            binary = root / "llama-cli"
            binary.write_text("binary", encoding="utf-8")
            completed = subprocess.CompletedProcess([], 0, stdout="Hello world!", stderr="")
            with patch("wikitron.model_input.run_command", return_value=completed) as run:
                result = resolve_model_input(
                    str(model), inference_binary=str(binary),
                    resources=ResourceLimits(threads=2, context_size=128, batch_size=64, ubatch_size=32, gpu_layers=0),
                )
            self.assertEqual(result.source, "local")
            self.assertFalse(result.downloaded)
            self.assertEqual(result.validation["prompt"], "Hello world")
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("-m") + 1], str(model))
            self.assertEqual(command[command.index("-p") + 1], "Hello world")

    def test_bad_gguf_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "bad.gguf"
            model.write_text("not a model", encoding="utf-8")
            with self.assertRaises(ModelInputError):
                resolve_model_input(str(model))

    def test_huggingface_download_selects_single_gguf(self):
        with tempfile.TemporaryDirectory() as directory:
            def download(command, *, timeout_seconds):
                local_dir = Path(command[command.index("--local-dir") + 1])
                (local_dir / "nested").mkdir(parents=True)
                (local_dir / "nested" / "model.gguf").write_bytes(b"GGUF")
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch("wikitron.model_input.run_command", side_effect=download) as run:
                result = resolve_model_input(
                    "jindra12/WikiTron-Model", output_root=directory, validate=False
                )
            self.assertEqual(result.source, "huggingface")
            self.assertTrue(result.downloaded)
            self.assertEqual(result.path.name, "model.gguf")
            command = run.call_args.args[0]
            self.assertEqual(command[:3], ["hf", "download", "jindra12/WikiTron-Model"])
            self.assertIn("--include", command)

    def test_multiple_ggufs_require_model_file(self):
        with tempfile.TemporaryDirectory() as directory:
            def download(command, *, timeout_seconds):
                local_dir = Path(command[command.index("--local-dir") + 1])
                local_dir.mkdir(parents=True)
                (local_dir / "one.gguf").write_bytes(b"GGUF")
                (local_dir / "two.gguf").write_bytes(b"GGUF")
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch("wikitron.model_input.run_command", side_effect=download):
                with self.assertRaisesRegex(ModelInputError, "--model-file"):
                    resolve_model_input("org/model", output_root=directory, validate=False)

    def test_prepare_model_cli_reports_resolution(self):
        result = ModelInputResult(Path("models/org__model/model.gguf"), "huggingface", True, None)
        output = io.StringIO()
        with patch("wikitron.cli.resolve_model_input", return_value=result) as resolver, redirect_stdout(output):
            status = main(["prepare-model", "--input-model", "org/model", "--skip-model-validation"])
        self.assertEqual(status, 0)
        self.assertIn('"source": "huggingface"', output.getvalue())
        self.assertEqual(resolver.call_args.kwargs["model_file"], "")


if __name__ == "__main__":
    unittest.main()
