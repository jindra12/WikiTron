import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from wikitron.config import TrainingConfig
from wikitron.progress import ProgressReporter, load_progress, read_progress_log
from wikitron.rag_process import progress_job
from wikitron.training import train_with_deadline


class ProgressTests(unittest.TestCase):
    def test_reporter_persists_counts_and_percentage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            reporter = ProgressReporter(path, "capabilities")
            reporter.stage_callback("regression", "running", {"completed": 1, "total": 4})
            reporter.stage_callback("regression", "completed", {"completed": 4, "total": 4})
            report = load_progress(path)
            self.assertEqual(report["component"], "capabilities")
            self.assertEqual(report["completed"], 4)
            self.assertEqual(report["total"], 4)
            self.assertEqual(report["percent"], 100.0)
            self.assertEqual(report["status"], "completed")

    def test_reads_graphrag_and_trainer_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            graphrag = Path(directory) / "graphrag.log"
            graphrag.write_text(
                "chunker progress: 10/40\r20 / 40\r", encoding="utf-8"
            )
            report = read_progress_log(graphrag)
            self.assertEqual(report["component"], "graphrag")
            self.assertEqual(report["completed"], 20)
            self.assertEqual(report["percent"], 50.0)

            trainer = Path(directory) / "trainer.log"
            trainer.write_text("] data=0000002/0000008 loss=1.0\n", encoding="utf-8")
            report = read_progress_log(trainer)
            self.assertEqual(report["component"], "lora")
            self.assertEqual(report["completed"], 2)
            self.assertEqual(report["total"], 8)
            self.assertEqual(report["percent"], 25.0)

    def test_managed_graphrag_progress_includes_process_state(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "process.json").write_text(
                json.dumps({"version": 1, "workspace": str(workspace), "status": "stopped"}),
                encoding="utf-8",
            )
            (workspace / "process.log").write_text(
                "chunker progress: 5/20\n", encoding="utf-8"
            )
            report = progress_job(workspace)
            self.assertEqual(report["status"], "stopped")
            self.assertEqual(report["percent"], 25.0)
            self.assertEqual(load_progress(workspace / "progress.json")["process"]["status"], "stopped")

    def test_trainer_callback_receives_log_progress_and_final_status(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "trainer.log"
            log.write_text("] data=0000002/0000004 loss=1.0\n", encoding="utf-8")
            process = Mock()
            process.wait.return_value = 0
            reports = []
            config = TrainingConfig(working_directory=directory, output_prefix="artifacts/adapter")
            with patch(
                "wikitron.training.resolve_model_input",
                return_value=SimpleNamespace(path=Path("model.gguf")),
            ), patch("wikitron.training.subprocess.Popen", return_value=process) as popen:
                result = train_with_deadline(
                    config, log_path=log, progress_callback=reports.append
                )
            self.assertTrue(result.completed)
            self.assertEqual(reports[-1]["status"], "completed")
            self.assertEqual(reports[-1]["completed"], 2)
            self.assertEqual(reports[-1]["percent"], 50.0)
            self.assertEqual(popen.call_args.kwargs["env"]["GGML_OPT_LINE_PROGRESS"], "1")


if __name__ == "__main__":
    unittest.main()
