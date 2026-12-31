import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from wikitron.cli import build_parser
from wikitron.clients import HttpRetriever
from wikitron.config import RetrieverConfig, Settings
from wikitron.schedules import create_schedule, run_due_schedules
from wikitron.rag_input import (
    LocalRagRetriever,
    RagInputError,
    make_retriever,
    resolve_rag_input,
)


class RagInputTests(unittest.TestCase):
    def test_local_jsonl_builds_and_searches_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "wiki.jsonl"
            source.write_text(
                json.dumps({"title": "Alpha", "text": "Alpha fact text."}) + "\n"
                + json.dumps({"title": "Beta", "text": "Beta fact text."}) + "\n",
                encoding="utf-8",
            )
            index = root / "index.sqlite3"
            result = resolve_rag_input(str(source))
            retriever = make_retriever(RetrieverConfig(input=str(source), index_path=str(index)))
            self.assertIsInstance(retriever, LocalRagRetriever)
            matches = retriever.search("Alpha", limit=1)
            self.assertEqual(matches[0]["title"], "Alpha")
            self.assertEqual(matches[0]["data"]["text"], "Alpha fact text.")
            retriever.close()
            self.assertEqual(result.source, "local")

    def test_huggingface_download_selects_requested_file(self):
        with tempfile.TemporaryDirectory() as directory:
            def download(command, *, timeout_seconds):
                local_dir = Path(command[command.index("--local-dir") + 1])
                local_dir.mkdir(parents=True, exist_ok=True)
                (local_dir / "passages.jsonl").write_text(
                    json.dumps({"text": "retrieved"}) + "\n", encoding="utf-8"
                )
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch("wikitron.rag_input.run_command", side_effect=download) as run:
                result = resolve_rag_input(
                    "datasets/example/wikipedia",
                    file="passages.jsonl",
                    output_root=directory,
                )
            self.assertEqual(result.source, "huggingface")
            self.assertEqual(result.repo_type, "dataset")
            self.assertEqual(result.path.name, "passages.jsonl")
            command = run.call_args.args[0]
            self.assertIn("dataset", command)
            self.assertIn("passages.jsonl", command)

    def test_huggingface_multiple_files_require_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            def download(command, *, timeout_seconds):
                local_dir = Path(command[command.index("--local-dir") + 1])
                local_dir.mkdir(parents=True, exist_ok=True)
                for name in ("one.jsonl", "two.jsonl"):
                    (local_dir / name).write_text(json.dumps({"text": name}) + "\n")
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch("wikitron.rag_input.run_command", side_effect=download):
                with self.assertRaisesRegex(RagInputError, "--rag-file"):
                    resolve_rag_input("example/wikipedia", output_root=directory)

    def test_http_retriever_remains_default(self):
        self.assertIsInstance(make_retriever(RetrieverConfig()), HttpRetriever)

    def test_cli_accepts_rag_input_options(self):
        args = build_parser().parse_args([
            "evaluate", "--input", "input.jsonl", "--rag-input", "example/wiki",
            "--rag-file", "passages.jsonl", "--rag-repo-type", "dataset",
        ])
        self.assertEqual(args.rag_input, "example/wiki")
        self.assertEqual(args.rag_file, "passages.jsonl")
        self.assertEqual(args.rag_repo_type, "dataset")

    def test_batch_and_schedule_parsers_accept_rag_input(self):
        for argv in (
            ["batch", "--for", "1h", "--rag-input", "example/wiki"],
            ["schedule", "add", "--name", "rag", "--every", "1h", "--rag-input", "example/wiki"],
            ["main-train", "--rag-input", "example/wiki"],
        ):
            with self.subTest(argv=argv):
                self.assertEqual(build_parser().parse_args(argv).rag_input, "example/wiki")

    def test_saved_schedule_passes_rag_options_to_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = str(Path(directory) / "schedules.json")
            now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
            create_schedule(
                "rag", path=registry, kind="once", at=now.isoformat(), duration="1h",
                options={"rag_input": "example/wiki", "rag_file": "passages.jsonl"}, now=now,
                managed=False,
            )
            with patch(
                "wikitron.schedules.run_batch",
                return_value={"status": "completed", "report": "report.md"},
            ) as run:
                run_due_schedules(Settings(), path=registry, now=now)
            self.assertEqual(run.call_args.kwargs["rag_input"], "example/wiki")
            self.assertEqual(run.call_args.kwargs["rag_file"], "passages.jsonl")


if __name__ == "__main__":
    unittest.main()
