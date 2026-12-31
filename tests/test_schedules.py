import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from wikitron.config import Settings
from wikitron.schedules import (
    create_schedule,
    due_schedules,
    get_schedule,
    list_schedules,
    remove_schedule,
    restart_schedule,
    run_due_schedules,
    stop_schedule,
    update_schedule,
)


class ScheduleTests(unittest.TestCase):
    def test_crud_and_one_off_due_run(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = f"{directory}/schedules.json"
            now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
            record = create_schedule(
                "one-off", path=registry, kind="once",
                at="2026-01-01T12:00:00+00:00", duration="30m", now=now, managed=False,
            )
            self.assertEqual(len(list_schedules(registry)), 1)
            self.assertEqual(get_schedule(record["id"], registry)["name"], "one-off")
            update_schedule(record["id"], path=registry, enabled=False)
            self.assertEqual(due_schedules(registry, now), [])
            update_schedule(record["id"], path=registry, enabled=True)
            self.assertEqual(len(due_schedules(registry, now)), 1)
            with patch(
                "wikitron.schedules.run_batch",
                return_value={"status": "completed", "report": "report.md"},
            ) as run:
                results = run_due_schedules(Settings(), path=registry, now=now)
            self.assertEqual(results[0]["status"], "completed")
            self.assertIsNone(get_schedule(record["id"], registry)["next_run"])
            self.assertIn("runs", run.call_args.kwargs["output_dir"].as_posix())
            remove_schedule(record["id"], registry)
            self.assertEqual(list_schedules(registry), [])

    def test_interval_advances_next_run(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = f"{directory}/schedules.json"
            now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
            record = create_schedule(
                "recurring", path=registry, kind="interval", every="1h",
                duration="30m", at="2026-01-01T12:00:00+00:00", now=now,
                options={"data_dir": "custom-data"}, managed=False,
            )
            with patch(
                "wikitron.schedules.run_batch",
                return_value={"status": "paused", "report": "report.md"},
            ):
                run_due_schedules(Settings(), path=registry, now=now)
            saved = get_schedule(record["id"], registry)
            self.assertEqual(saved["last_status"], "paused")
            self.assertEqual(saved["next_run"], "2026-01-01T14:00:00+01:00")
            updated = update_schedule(
                record["id"], path=registry, duration="45m", options={"input_model": "other.gguf"}
            )
            self.assertEqual(updated["next_run"], saved["next_run"])
            self.assertEqual(updated["options"]["data_dir"], "custom-data")
            self.assertEqual(updated["options"]["input_model"], "other.gguf")

    def test_due_schedules_normalizes_naive_clock_in_schedule_zone(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = f"{directory}/schedules.json"
            record = create_schedule(
                "timezone", path=registry, kind="once",
                at="2026-01-01T11:30:00+00:00", duration="30m", managed=False,
            )
            def fake_now(zone=None):
                if zone is None:
                    return datetime(2026, 1, 1, 12, 0)
                return datetime(2026, 1, 1, 13, 0, tzinfo=zone)

            with patch("wikitron.schedules.datetime") as clock:
                clock.now.side_effect = fake_now
                clock.fromisoformat.side_effect = datetime.fromisoformat
                due = due_schedules(registry)
            self.assertEqual([item["id"] for item in due], [record["id"]])

    def test_managed_schedule_persists_payload_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = f"{directory}/schedules.json"
            now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
            record = create_schedule(
                "managed", path=registry, kind="once",
                at=now.isoformat(), duration="30m", now=now,
                options={"batch_output_dir": f"{directory}/batch"},
            )
            with patch(
                "wikitron.schedules.start_job",
                side_effect=[
                    {"run_id": "run-1", "status": "running"},
                    {"run_id": "run-2", "status": "running"},
                ],
            ) as start, patch(
                "wikitron.schedules.status_job",
                return_value={"run_id": "run-1", "status": "stopped"},
            ):
                first = run_due_schedules(Settings(), path=registry, now=now)
                self.assertEqual(first[0]["status"], "running")
                saved = get_schedule(record["id"], registry)
                self.assertEqual(saved["active_run_id"], "run-1")
                self.assertFalse(start.call_args.kwargs["payload"]["reset"])
                resumed_at = now + timedelta(minutes=30)
                second = run_due_schedules(Settings(), path=registry, now=resumed_at)
                self.assertEqual(second[0]["status"], "running")
                self.assertEqual(start.call_count, 2)
                self.assertFalse(start.call_args.kwargs["payload"]["reset"])
                self.assertEqual(
                    get_schedule(record["id"], registry)["active_run_id"], "run-2"
                )

    def test_stop_and_restart_managed_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = f"{directory}/schedules.json"
            now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
            record = create_schedule(
                "controlled", path=registry, kind="once",
                at=now.isoformat(), duration="30m", now=now,
                options={"batch_output_dir": f"{directory}/batch"},
            )
            with patch(
                "wikitron.schedules.stop_job",
                return_value={"run_id": "run-1", "status": "stopped", "stopped_at": "now"},
            ):
                stopped = stop_schedule(record["id"], path=registry)
            self.assertEqual(stopped["status"], "paused")
            self.assertEqual(get_schedule(record["id"], registry)["last_status"], "paused")
            result = json.loads(
                (Path(directory) / "batch" / "runs" / record["id"] / "schedule-result.json").read_text()
            )
            self.assertEqual(result["status"], "paused")
            with patch("wikitron.schedules.stop_job"), patch(
                "wikitron.schedules.start_job", return_value={"run_id": "run-2", "status": "running"}
            ):
                restarted = restart_schedule(Settings(), record["id"], path=registry)
            self.assertEqual(restarted["status"], "running")
            self.assertEqual(get_schedule(record["id"], registry)["active_run_id"], "run-2")


if __name__ == "__main__":
    unittest.main()
