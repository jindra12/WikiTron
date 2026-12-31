"""Execute one managed schedule job from its SSD-backed job payload."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from .config import Settings
from .rag_process import write_json_atomic
from .schedules import SCHEDULE_RESULT_FILENAME, run_schedule


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="managed schedule job JSON")
    args = parser.parse_args(argv)
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    payload = job.get("payload", {})
    output = Path(payload.get("output_dir", job["workspace"]))
    try:
        settings = Settings.from_dict(payload["settings"])
        record = payload["schedule"]
        result = run_schedule(
            settings,
            record,
            start_at=datetime.fromisoformat(payload["start_at"]),
            end_at=datetime.fromisoformat(payload["end_at"]),
            output_dir=output,
            reset=bool(payload.get("reset", False)),
            now=datetime.fromisoformat(payload["now"]),
        )
    except Exception as exc:
        result = {
            "status": "failed",
            "error": str(exc),
            "report": str(output / "report.md"),
        }
    result["run_id"] = job["run_id"]
    result.setdefault("report", str(output / "report.md"))
    write_json_atomic(output / SCHEDULE_RESULT_FILENAME, result)
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0 if result["status"] != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
