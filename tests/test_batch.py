import json
import subprocess
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from wikitron.batch import BatchError, next_window, parse_duration, pause_saved_batch, run_batch
from wikitron.config import Settings, TrainingConfig
from wikitron.training import TrainingRunResult, train_with_deadline


class BatchTests(unittest.TestCase):
    def test_duration_and_overnight_window(self):
        self.assertEqual(parse_duration("30m"), 1800)
        self.assertEqual(parse_duration("1h30m"), 5400)
        self.assertEqual(parse_duration("2d"), 172800)
        with self.assertRaises(BatchError):
            parse_duration("tomorrow")
        zone = ZoneInfo("Europe/Prague")
        start, end, inside = next_window(
            datetime(2026, 1, 2, 1, 0, tzinfo=zone), "22:00", "02:00"
        )
        self.assertTrue(inside)
        self.assertEqual(start.day, 1)
        self.assertEqual(end.day, 2)

    def test_relative_run_writes_paused_report_and_state(self):
        datasets = {"training": [], "regression": [], "final_validation": []}
        fixed = datetime(2026, 1, 1, 12, 0, tzinfo=ZoneInfo("Europe/Prague"))
        with tempfile.TemporaryDirectory() as directory, patch(
            "wikitron.batch.generate_datasets", return_value=datasets
        ), patch("wikitron.batch.train_with_deadline") as trainer, patch(
            "wikitron.batch.time.time", return_value=fixed.timestamp()
        ):
            trainer.return_value = TrainingRunResult(Path("adapter"), False, True, -15)
            result = run_batch(
                Settings(), duration="1h", output_dir=directory, now=fixed,
            )
            self.assertEqual(result["status"], "paused")
            state = json.loads((Path(directory) / "state.json").read_text())
            self.assertEqual(state["stages"]["generate"], "completed")
            self.assertEqual(state["stages"]["train"], "paused")
            self.assertIn("paused", (Path(directory) / "report.md").read_text())
            self.assertEqual(
                trainer.call_args.kwargs["deadline"],
                datetime(2026, 1, 1, 13, 0, tzinfo=ZoneInfo("Europe/Prague")).timestamp(),
            )
            state["status"] = "running"
            (Path(directory) / "state.json").write_text(json.dumps(state))
            paused = pause_saved_batch(Path(directory), {"reason": "test stop"})
            self.assertEqual(paused["status"], "paused")
            self.assertEqual(paused["window"], state["window"])

    def test_clock_window_waits_without_starting_pipeline(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "wikitron.batch._run_simple_pipeline"
        ) as pipeline:
            result = run_batch(
                Settings(), start="05:00", end="09:00", output_dir=directory,
                now=datetime(2026, 1, 1, 12, 0, tzinfo=ZoneInfo("Europe/Prague")),
            )
            self.assertEqual(result["status"], "waiting")
            pipeline.assert_not_called()
            self.assertTrue((Path(directory) / "report.md").exists())

    def test_trainer_deadline_terminates_and_resume_flag_is_passed(self):
        with tempfile.TemporaryDirectory() as directory:
            process = Mock()
            process.wait.side_effect = [subprocess.TimeoutExpired("trainer", 0), 0]
            config = TrainingConfig(working_directory=directory, output_prefix="artifacts/adapter")
            with patch("wikitron.training.resolve_model_input", return_value=SimpleNamespace(path=Path("model.gguf"))), patch("wikitron.training.subprocess.Popen", return_value=process) as popen:
                result = train_with_deadline(
                    config, deadline=time.time() + 1, resume=True,
                    log_path=Path(directory) / "trainer.log",
                )
            self.assertTrue(result.paused)
            self.assertIn("--resume", popen.call_args.args[0])
            process.terminate.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
