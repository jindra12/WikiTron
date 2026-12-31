import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from wikitron.config import TrainingConfig
from wikitron.progress import (
    ProgressReporter,
    format_progress,
    load_progress,
    make_workflow_progress,
    read_progress_log,
)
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

    def test_graphrag_report_separates_stage_and_pipeline_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            reporter = ProgressReporter(path, "graphrag")
            pipeline = make_workflow_progress(
                ["load_input_documents", "create_base_text_units", "extract_graph"],
                {"load_input_documents", "create_base_text_units"},
            )
            reporter.write({
                "component": "graphrag",
                "stage": "extract_graph",
                "status": "running",
                "completed": 1512,
                "total": 2387043,
                "pipeline": pipeline,
            })
            report = load_progress(path)
            self.assertEqual(report["percent"], 0.06)
            self.assertEqual(report["pipeline"]["percent"], 66.67)
            self.assertIn("pipeline 66.67% (2/3 workflows)", format_progress(report))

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

    def test_managed_graphrag_progress_preserves_workflow_report(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "process.json").write_text(
                json.dumps({"version": 1, "workspace": str(workspace), "status": "stopped"}),
                encoding="utf-8",
            )
            (workspace / "process.log").write_text("chunker progress: 5/20\n", encoding="utf-8")
            detailed = {
                "component": "graphrag",
                "stage": "extract_graph",
                "status": "running",
                "pipeline": {"completed": 3, "total": 10, "percent": 30.0},
            }
            (workspace / "progress.json").write_text(json.dumps(detailed), encoding="utf-8")
            report = progress_job(workspace)
            self.assertEqual(report["stage"], "extract_graph")
            self.assertEqual(report["completed"], 5)
            self.assertEqual(report["total"], 20)
            self.assertEqual(report["percent"], 25.0)
            self.assertEqual(report["pipeline"]["percent"], 30.0)
            self.assertEqual(report["status"], "stopped")

    def test_graphrag_callbacks_track_workflow_and_pipeline(self):
        from graphrag.cli import index as index_cli
        from wikitron.graphrag_compat import install_progress_compat

        class DummyCallbacks:
            def pipeline_start(self, names):
                pass

            def workflow_start(self, name, instance):
                pass

            def progress(self, progress):
                pass

            def workflow_end(self, name, instance):
                pass

            def pipeline_end(self, results):
                pass

            def pipeline_error(self, error):
                pass

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            with patch.object(sys, "argv", ["graphrag", "index", "--root", str(workspace)]), patch.object(
                index_cli, "ConsoleWorkflowCallbacks", DummyCallbacks
            ):
                install_progress_compat()
                callbacks = index_cli.ConsoleWorkflowCallbacks()
                callbacks.pipeline_start(["first", "second"])
                callbacks.workflow_start("first", None)
                callbacks.progress(SimpleNamespace(completed_items=5, total_items=20, description="items"))
                report = load_progress(workspace / "progress.json")
                self.assertEqual(report["stage"], "first")
                self.assertEqual(report["percent"], 25.0)
                self.assertEqual(report["pipeline"]["completed"], 0)
                callbacks.workflow_end("first", None)
                report = load_progress(workspace / "progress.json")
                self.assertEqual(report["pipeline"]["percent"], 50.0)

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
