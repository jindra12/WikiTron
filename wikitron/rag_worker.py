"""Execute one command for the SSD-backed RAG process controller."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import traceback
from pathlib import Path

from .rag_process import _now, result_path, write_json_atomic


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="managed job JSON file")
    args = parser.parse_args(argv)
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    workspace = Path(job["workspace"])
    try:
        completed = subprocess.run(
            job["command"],
            cwd=job.get("cwd"),
            env=os.environ.copy(),
            check=False,
        )
        result = {
            "version": 1,
            "run_id": job["run_id"],
            "status": "completed" if completed.returncode == 0 else "failed",
            "returncode": completed.returncode,
            "finished_at": _now(),
        }
    except Exception as exc:
        traceback.print_exc()
        result = {
            "version": 1,
            "run_id": job["run_id"],
            "status": "failed",
            "returncode": None,
            "error": str(exc),
            "finished_at": _now(),
        }
    write_json_atomic(result_path(workspace), result)
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
