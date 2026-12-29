import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wikitron.clients import RagChatClient, ToolCallingChatClient
from wikitron.config import CapabilityConfig, MainTrainingConfig, load_config
from wikitron.main_training import (
    MainTrainingStore,
    grade_answer,
    parse_grade_verdict,
    parse_question_batch,
    run_main_training,
    update_main_training_config,
)


class FakeClient:
    def __init__(self, model="model", answer="answer"):
        self.config = SimpleNamespace(model=model)
        self.answer = answer
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.answer


class FakeValidator(FakeClient):
    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return json.dumps(
            {
                "examples": [
                    {"prompt": "question one", "answer": "reference one", "category": "history"},
                    {"prompt": "question two", "answer": "reference two", "category": "medicine"},
                ]
            }
        )


class FakeSearch:
    def __init__(self):
        self.calls = []

    def search(self, query, *, limit=5):
        self.calls.append((query, limit))
        return [{"title": "Google", "link": "https://example.test", "snippet": "evidence"}]


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search(self, query, *, limit=5):
        self.calls.append((query, limit))
        return [{"text": "Wikipedia evidence"}]


def verdict(rating):
    return {
        "rating": rating,
        "correct": rating >= 50,
        "reason": "graded",
        "sources": ["https://example.test"],
        "evidence": [{"snippet": "Google evidence"}],
    }


class MainTrainingTests(unittest.TestCase):
    def test_parsing_and_defaults(self):
        self.assertEqual(MainTrainingConfig().question_count, 3000)
        self.assertEqual(MainTrainingConfig().regression_std_dev, 2.0)
        examples = parse_question_batch(
            json.dumps(
                {"examples": [{"prompt": "p", "answer": "a", "category": "history"}]}
            ),
            1,
        )
        self.assertEqual(examples[0]["category"], "history")
        with self.assertRaises(ValueError):
            parse_question_batch('{"examples": []}', 1)
        parsed = parse_grade_verdict(
            '{"rating": 65, "correct": true, "reason": "ok", "sources": ["source"]}'
        )
        self.assertEqual(parsed["rating"], 65)
        with self.assertRaises(ValueError):
            parse_grade_verdict('{"rating": 101, "correct": true}')

    def test_tool_calling_client_returns_tool_result_to_validator(self):
        class RawClient:
            config = SimpleNamespace(model="validator")

            def __init__(self):
                self.responses = [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "google_search",
                                    "arguments": '{"query": "fact"}',
                                },
                            }
                        ],
                    },
                    {"role": "assistant", "content": "finished"},
                ]
                self.calls = []

            def complete_message(self, messages, **kwargs):
                self.calls.append((messages, kwargs))
                return self.responses.pop(0)

        raw = RawClient()
        client = ToolCallingChatClient(
            raw, [{"type": "function"}], lambda call: {"results": ["evidence"]}
        )
        self.assertEqual(client.complete([{"role": "user", "content": "question"}]), "finished")
        self.assertEqual(len(raw.calls), 2)
        self.assertEqual(raw.calls[1][0][-1]["role"], "tool")
        self.assertIn("evidence", raw.calls[1][0][-1]["content"])
        self.assertIn("tools", raw.calls[0][1])

    def test_rag_client_retrieves_and_adds_policy(self):
        tested = FakeClient()
        retriever = FakeRetriever()
        client = RagChatClient(tested, retriever, policy="Doubt everything")
        self.assertEqual(client.complete([{"role": "user", "content": "basic fact"}]), "answer")
        messages = tested.calls[0][0]
        self.assertEqual(messages[0]["content"], "Doubt everything")
        self.assertIn("Wikipedia evidence", messages[1]["content"])
        self.assertEqual(retriever.calls, [("basic fact", 3)])

    def test_grade_answer_uses_google_evidence(self):
        validator = FakeClient()
        validator.complete = lambda messages, **kwargs: json.dumps(
            {"rating": 80, "correct": True, "reason": "ok", "sources": []}
        )
        search = FakeSearch()
        result = grade_answer(
            validator,
            search,
            {"prompt": "question", "answer": "reference", "category": "history"},
            "answer",
            run="baseline",
            result_limit=2,
        )
        self.assertEqual(result["rating"], 80)
        self.assertEqual(search.calls, [("question", 2)])

    def test_workflow_persists_results_and_passes_both_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "results.sqlite3"
            config = MainTrainingConfig(
                question_count=2,
                batch_size=2,
                database=str(database),
                output_dir=str(root / "output"),
            )
            regression = {"run_id": 99, "passed": True, "threshold": 61}
            with patch(
                "wikitron.main_training.grade_answer",
                side_effect=[verdict(60), verdict(80), verdict(90), verdict(100)],
            ), patch(
                "wikitron.main_training.run_capability_workflow", return_value=regression
            ) as regression_run:
                result = run_main_training(
                    FakeClient("baseline", "base answer"),
                    FakeClient("candidate", "candidate answer"),
                    FakeValidator(),
                    FakeRetriever(),
                    FakeSearch(),
                    config,
                    capability_config=CapabilityConfig(count=1, database=str(database)),
                    agents_policy="Doubt everything",
                )
            self.assertTrue(result["passed"])
            self.assertEqual(result["improvement_threshold"], 95)
            self.assertEqual(regression_run.call_args.kwargs["regression_std_dev"], 2.0)
            with sqlite3.connect(database) as connection:
                run = connection.execute(
                    "SELECT status, passed, regression_run_id, regression_passed "
                    "FROM main_training_runs"
                ).fetchone()
                rows = connection.execute(
                    "SELECT baseline_rating, candidate_rating, candidate_evidence_json "
                    "FROM main_training_results ORDER BY prompt_index"
                ).fetchall()
            self.assertEqual(run, ("completed", 1, 99, 1))
            self.assertEqual([row[:2] for row in rows], [(60, 90), (80, 100)])
            self.assertTrue(all(row[2] for row in rows))
            self.assertTrue((root / "output" / "baseline.jsonl").exists())
            self.assertTrue((root / "output" / "train.jsonl").exists())

    def test_improvement_failure_skips_regression(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "results.sqlite3"
            config = MainTrainingConfig(
                question_count=1,
                batch_size=1,
                database=str(database),
                output_dir=str(root / "output"),
            )
            with patch(
                "wikitron.main_training.grade_answer",
                side_effect=[verdict(50), verdict(40)],
            ), patch("wikitron.main_training.run_capability_workflow") as regression_run:
                # The fake validator returns two examples, so use a one-example response.
                with patch(
                    "wikitron.main_training.parse_question_batch",
                    return_value=[{"prompt": "p", "answer": "a", "category": "history"}],
                ):
                    result = run_main_training(
                        FakeClient("baseline", "base"),
                        FakeClient("candidate", "candidate"),
                        FakeValidator(),
                        FakeRetriever(),
                        FakeSearch(),
                        config,
                        agents_policy="Doubt everything",
                    )
            self.assertFalse(result["passed"])
            self.assertIsNone(result["regression"])
            regression_run.assert_not_called()
            with sqlite3.connect(database) as connection:
                status = connection.execute("SELECT status FROM main_training_runs").fetchone()[0]
            self.assertEqual(status, "stopped")

    def test_config_update_is_idempotent_and_preserves_other_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text('[verifier]\nmodel = "old"\n', encoding="utf-8")
            config = MainTrainingConfig(question_count=7)
            self.assertTrue(update_main_training_config(path, config))
            first = path.read_text(encoding="utf-8")
            self.assertFalse(update_main_training_config(path, config))
            self.assertEqual(path.read_text(encoding="utf-8"), first)
            loaded = load_config(path)
            self.assertEqual(loaded.main_training.question_count, 7)
            self.assertEqual(loaded.verifier.model, "old")


if __name__ == "__main__":
    unittest.main()
