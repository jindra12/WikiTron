import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wikitron.config import TrainingConfig
from wikitron.resources import ResourceLimits
from wikitron.training import adapter_path, build_trainer_command, train


class TrainingTests(unittest.TestCase):
    def test_command_and_adapter_path(self):
        config = TrainingConfig(
            resources=ResourceLimits(threads=2, context_size=128, batch_size=64, ubatch_size=32, gpu_layers=0),
            gradient_checkpoint=True,
            early_stop=2,
            stop_after=3,
        )
        command = build_trainer_command(config)
        self.assertEqual(command[0], config.trainer_path)
        self.assertIn("--grad-checkpoint", command)
        self.assertIn("--early-stop", command)
        self.assertIn("--stop-after", command)
        self.assertEqual(adapter_path(config), Path("artifacts/adapter.lora.gguf"))
        with self.assertRaises(ValueError):
            build_trainer_command(TrainingConfig(epochs=0))

    def test_train_runs_in_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            config = TrainingConfig(working_directory=directory, output_prefix="artifacts/adapter")
            with patch("wikitron.training.resolve_model_input", return_value=SimpleNamespace(path=Path("model.gguf"))), patch("wikitron.training.run_command") as mocked:
                result = train(config)
                self.assertEqual(result, Path("artifacts/adapter.lora.gguf"))
                self.assertEqual(mocked.call_args.kwargs["cwd"], directory)
                self.assertTrue((Path(directory) / "artifacts").is_dir())


if __name__ == "__main__":
    unittest.main()
