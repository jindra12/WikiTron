import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from wikitron.config import Settings
from wikitron.schedules import (
    create_schedule,
    due_schedules,
    get_schedule,
    list_schedules,
    remove_schedule,
    run_due_schedules,
    update_schedule,
)


class ScheduleTests(unittest.TestCase):
    def test_crud_and_one_off_due_run(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = f"{directory}/schedules.json"
            now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
            record = create_schedule(
                "one-off", path=registry, kind="once",
                at="2026-01-01T12:00:00+00:00", duration="30m", now=now,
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
                options={"data_dir": "custom-data"},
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


if __name__ == "__main__":
    unittest.main()
