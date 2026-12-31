import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from wikitron.rag_process import (
    log_path,
    restart_job,
    result_path,
    start_job,
    state_path,
    status_job,
    stop_job,
)

ROOT = Path(__file__).resolve().parent.parent


class RagProcessTests(unittest.TestCase):
    def _wait_for_result(self, workspace: Path) -> dict:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            state = status_job(workspace)
            if state.get("status") in {"completed", "failed"}:
                return state
            time.sleep(0.05)
        self.fail(f"process did not finish: {status_job(workspace)}")

    def test_completed_job_persists_state_result_and_log(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "rag" / "large"
            try:
                start_job(workspace, [sys.executable, "-c", "print('rag-ok')"], cwd=ROOT)
                state = self._wait_for_result(workspace)
                self.assertEqual(state["status"], "completed")
                self.assertEqual(state["returncode"], 0)
                self.assertTrue(state_path(workspace).is_file())
                self.assertTrue(result_path(workspace).is_file())
                self.assertIn("rag-ok", log_path(workspace).read_text(encoding="utf-8"))
            finally:
                stop_job(workspace, timeout=5)

    def test_failed_job_records_return_code(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "rag" / "large"
            try:
                start_job(workspace, [sys.executable, "-c", "raise SystemExit(7)"], cwd=ROOT)
                state = self._wait_for_result(workspace)
                self.assertEqual(state["status"], "failed")
                self.assertEqual(state["returncode"], 7)
            finally:
                stop_job(workspace, timeout=5)

    def test_job_payload_is_available_to_child_command(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "rag" / "large"
            command = [
                sys.executable,
                "-c",
                "import json, sys; print(json.load(open(sys.argv[1]))['payload']['value'])",
                "{job}",
            ]
            try:
                start_job(workspace, command, cwd=ROOT, payload={"value": "payload-ok"})
                state = self._wait_for_result(workspace)
                self.assertEqual(state["status"], "completed")
                self.assertIn("payload-ok", log_path(workspace).read_text(encoding="utf-8"))
            finally:
                stop_job(workspace, timeout=5)

    def test_restart_replaces_managed_process(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "rag" / "large"
            command = [sys.executable, "-c", "import time; time.sleep(30)"]
            try:
                first = start_job(workspace, command, cwd=ROOT)
                second = restart_job(workspace, command, cwd=ROOT, timeout=5)
                self.assertNotEqual(first["run_id"], second["run_id"])
                self.assertEqual(status_job(workspace)["status"], "running")
            finally:
                stop_job(workspace, timeout=5)
            self.assertEqual(status_job(workspace)["status"], "stopped")

    def test_unobtrusive_job_persists_state_and_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "rag" / "large"
            settings = {
                "enabled": True,
                "router_url": "http://127.0.0.1:1",
                "yield_seconds": 0.1,
                "poll_seconds": 0.05,
            }
            try:
                start_job(
                    workspace,
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    cwd=ROOT,
                    payload={"unobtrusive": settings},
                )
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    state = status_job(workspace)
                    if state.get("unobtrusive", {}).get("status") == "running":
                        break
                    time.sleep(0.05)
                else:
                    self.fail(f"supervised job did not start: {status_job(workspace)}")
                stopped = stop_job(workspace, timeout=5)
                self.assertEqual(stopped["status"], "stopped")
                self.assertEqual(stopped["unobtrusive"]["status"], "stopped")
            finally:
                stop_job(workspace, timeout=5)


if __name__ == "__main__":
    unittest.main()
