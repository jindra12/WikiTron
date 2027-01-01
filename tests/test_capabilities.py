import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wikitron.capabilities import (
    build_generation_prompt,
    generate_examples,
    parse_generated_examples,
    parse_rating_verdict,
    rating_statistics,
    run_capability_workflow,
)
from wikitron.cli import main
from wikitron.config import CapabilityConfig


class GenerationClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.responses.pop(0)


class TestedClient:
    def __init__(self, model="tested-model", answer="tested answer"):
        self.config = SimpleNamespace(model=model)
        self.answer = answer

    def complete(self, messages, **kwargs):
        return self.answer


class ValidatorClient:
    config = SimpleNamespace(model="validator-model")


class CapabilityTests(unittest.TestCase):
    def test_generation_prompt_and_parsing(self):
        prompt = build_generation_prompt("test-capability-a", 2, offset=1, previous_prompts=["old"])
        self.assertIn("test-capability-a", prompt)
        self.assertIn("exactly 2", prompt)
        self.assertIn("old", prompt)
        examples = parse_generated_examples(
            json.dumps(
                {
                    "examples": [
                        {"prompt": "p1", "answer": "a1", "ability": "test-capability-a"},
                        {"prompt": "p2", "answer": "a2", "ability": "test-capability-b"},
                    ]
                }
            ),
            2,
        )
        self.assertEqual(examples[0]["prompt"], "p1")
        for text in ("{}", '{"examples": []}', '{"examples": [{"prompt": "p"}]}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_generated_examples(text, 1)
        verdict = parse_rating_verdict(
            '{"baseline": {"rating": 65, "reason": "ok"}, '
            '"candidate": {"rating": 70, "reason": "better"}}'
        )
        self.assertEqual(verdict["baseline"]["rating"], 65)
        self.assertEqual(verdict["candidate"]["rating"], 70)
        with self.assertRaises(ValueError):
            parse_rating_verdict('{"baseline": {"rating": 101}, "candidate": {"rating": 50}}')
        stats = rating_statistics([63, 67])
        self.assertEqual(stats["mean"], 65)
        self.assertEqual(stats["std_dev"], 2)
        self.assertEqual(stats["mean"] - 2 * stats["std_dev"], 61)

    def test_generation_batches_and_rejects_duplicates(self):
        responses = [
            json.dumps(
                {
                    "examples": [
                        {"prompt": "p1", "answer": "a1", "ability": "test-capability-a"},
                        {"prompt": "p2", "answer": "a2", "ability": "test-capability-a"},
                    ]
                }
            ),
            json.dumps(
                {"examples": [{"prompt": "p3", "answer": "a3", "ability": "test-capability-b"}]}
            ),
        ]
        client = GenerationClient(responses)
        config = CapabilityConfig(count=3, batch_size=2, capabilities="test-capability-a")
        progress = []
        examples = generate_examples(
            client,
            config,
            progress_callback=lambda stage, status, details: progress.append((stage, status, details)),
        )
        self.assertEqual(len(examples), 3)
        self.assertEqual(progress[-1][1], "completed")
        self.assertEqual(progress[-1][2]["completed"], 3)
        self.assertEqual(progress[-1][2]["total"], 3)
        self.assertEqual(len(client.calls), 2)
        self.assertIsNone(client.calls[0][1]["max_tokens"])
        self.assertIn("p1", client.calls[1][0][-1]["content"])
        self.assertEqual(client.calls[1][0][0]["role"], "system")
        self.assertIn("internet", client.calls[1][0][0]["content"])
        duplicate = GenerationClient(
            [
                json.dumps(
                    {"examples": [{"prompt": "same", "answer": "a", "ability": "test-capability-a"}]}
                )
                for _ in range(2)
            ]
        )
        with self.assertRaises(ValueError):
            generate_examples(
                duplicate,
                CapabilityConfig(count=2, batch_size=1, capabilities="test-capability-a"),
            )

    def test_generation_retries_until_exact_batch_size(self):
        too_many = [
            {"prompt": f"p{index}", "answer": f"a{index}", "ability": "test-capability-a"}
            for index in range(3)
        ]
        client = GenerationClient(
            [
                json.dumps({"examples": too_many}),
                json.dumps({"examples": too_many[:2]}),
            ]
        )
        examples = generate_examples(
            client,
            CapabilityConfig(count=2, batch_size=2, capabilities="test-capability-a"),
        )
        self.assertEqual(len(examples), 2)
        self.assertEqual(len(client.calls), 2)
        self.assertIsNone(client.calls[0][1]["max_tokens"])
        self.assertIn("exactly 2", client.calls[1][0][-1]["content"])

    def test_workflow_persists_run_and_results(self):
        examples = [
            {"prompt": "p1", "answer": "a1", "ability": "test-capability-a"},
            {"prompt": "p2", "answer": "a2", "ability": "test-capability-b"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            config = CapabilityConfig(
                count=2,
                batch_size=2,
                capabilities="test-capability-a and test-capability-b",
                database=str(database),
            )
            verdicts = [
                {
                    "baseline": {"rating": 63, "reason": "ok"},
                    "candidate": {"rating": 61, "reason": "ok"},
                },
                {
                    "baseline": {"rating": 67, "reason": "ok"},
                    "candidate": {"rating": 61, "reason": "ok"},
                },
            ]
            with patch("wikitron.capabilities.generate_examples", return_value=examples), patch(
                "wikitron.capabilities.rate_answers", side_effect=verdicts
            ):
                result = run_capability_workflow(
                    TestedClient("baseline-model", "base answer"),
                    TestedClient("candidate-model", "candidate answer"),
                    ValidatorClient(),
                    config,
                )
            self.assertTrue(result["passed"])
            self.assertEqual(result["total"], 2)
            self.assertEqual(result["baseline"]["mean"], 65)
            self.assertEqual(result["baseline"]["std_dev"], 2)
            self.assertEqual(result["candidate"]["mean"], 61)
            self.assertEqual(result["threshold"], 61)
            with sqlite3.connect(database) as connection:
                run = connection.execute(
                    "SELECT status, total, passed, baseline_model, candidate_model, "
                    "validator_model, baseline_mean, baseline_std_dev, candidate_mean, threshold "
                    "FROM capability_runs"
                ).fetchone()
                rows = connection.execute(
                    "SELECT prompt_index, baseline_answer, candidate_answer, "
                    "baseline_rating, candidate_rating FROM capability_results ORDER BY prompt_index"
                ).fetchall()
            self.assertEqual(
                run,
                ("completed", 2, 1, "baseline-model", "candidate-model", "validator-model", 65, 2, 61, 61),
            )
            self.assertEqual(
                rows,
                [(0, "base answer", "candidate answer", 63, 61), (1, "base answer", "candidate answer", 67, 61)],
            )

    def test_failed_workflow_marks_run_failed(self):
        example = [{"prompt": "p", "answer": "a", "ability": "test-capability-a"}]
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            config = CapabilityConfig(count=1, database=str(database))
            with patch("wikitron.capabilities.generate_examples", return_value=example), patch(
                "wikitron.capabilities.rate_answers", side_effect=ValueError("bad verdict")
            ):
                with self.assertRaises(ValueError):
                    run_capability_workflow(
                        TestedClient(), TestedClient(), ValidatorClient(), config
                    )
            with sqlite3.connect(database) as connection:
                status = connection.execute("SELECT status FROM capability_runs").fetchone()[0]
            self.assertEqual(status, "failed")

    def test_rating_gate_rejects_lower_candidate(self):
        example = [{"prompt": "p", "answer": "a", "ability": "test-capability-a"}]
        verdict = {
            "baseline": {"rating": 65, "reason": "original"},
            "candidate": {"rating": 60, "reason": "regression"},
        }
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            config = CapabilityConfig(count=1, database=str(database))
            with patch("wikitron.capabilities.generate_examples", return_value=example), patch(
                "wikitron.capabilities.rate_answers", return_value=verdict
            ):
                result = run_capability_workflow(
                    TestedClient(), TestedClient(), ValidatorClient(), config
                )
            self.assertFalse(result["passed"])
            self.assertEqual(result["threshold"], 65)
            with sqlite3.connect(database) as connection:
                passed = connection.execute("SELECT passed FROM capability_runs").fetchone()[0]
            self.assertEqual(passed, 0)

    def test_paused_regression_resumes_same_run(self):
        examples = [
            {"prompt": "p1", "answer": "a1", "ability": "test-capability-a"},
            {"prompt": "p2", "answer": "a2", "ability": "test-capability-b"},
        ]
        first_verdict = {
            "baseline": {"rating": 65, "reason": "ok"},
            "candidate": {"rating": 60, "reason": "ok"},
        }
        second_verdict = {
            "baseline": {"rating": 67, "reason": "ok"},
            "candidate": {"rating": 62, "reason": "ok"},
        }
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            config = CapabilityConfig(count=2, batch_size=2, database=str(database))
            with patch("wikitron.capabilities.generate_examples", return_value=examples), patch(
                "wikitron.capabilities.rate_answers", return_value=first_verdict
            ), patch("wikitron.capabilities.time.time", side_effect=[0, 100]):
                paused = run_capability_workflow(
                    TestedClient(), TestedClient(), ValidatorClient(), config, deadline=100
                )
            self.assertTrue(paused["paused"])
            with patch("wikitron.capabilities.generate_examples", return_value=[examples[1]]), patch(
                "wikitron.capabilities.rate_answers", return_value=second_verdict
            ):
                finished = run_capability_workflow(
                    TestedClient(), TestedClient(), ValidatorClient(), config,
                    resume_run_id=paused["run_id"],
                )
            self.assertEqual(finished["run_id"], paused["run_id"])
            self.assertEqual(finished["total"], 2)
            with sqlite3.connect(database) as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM capability_runs").fetchone()[0], 1)

    def test_capabilities_cli_command(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            result = {
                "run_id": 1,
                "passed": True,
                "total": 2,
                "database": str(database),
                "baseline": {"mean": 65, "std_dev": 2},
                "candidate": {"mean": 61, "std_dev": 0},
                "threshold": 61,
            }
            with patch("wikitron.cli.run_capability_workflow", return_value=result) as workflow:
                with redirect_stdout(io.StringIO()):
                    status = main(["capabilities", "--count", "2", "--database", str(database)])
            self.assertEqual(status, 0)
            config = workflow.call_args.args[3]
            self.assertEqual(config.count, 2)
            self.assertEqual(config.database, str(database))

    def test_nested_model_configuration(self):
        config = CapabilityConfig.from_dict(
            {"baseline": {"model": "original"}, "candidate": {"model": "trained"}}
        )
        self.assertEqual(config.baseline.model, "original")
        self.assertEqual(config.candidate.model, "trained")

    def test_capabilities_cli_fails_rating_gate(self):
        result = {
            "run_id": 1,
            "passed": False,
            "total": 1,
            "database": "results.sqlite3",
            "baseline": {"mean": 65, "std_dev": 2},
            "candidate": {"mean": 60, "std_dev": 0},
            "threshold": 61,
        }
        with patch("wikitron.cli.run_capability_workflow", return_value=result):
            with redirect_stdout(io.StringIO()):
                status = main(["capabilities"])
        self.assertEqual(status, 1)

    def test_default_capability_count_is_64(self):
        self.assertEqual(CapabilityConfig().count, 64)
        with self.assertRaises(ValueError):
            CapabilityConfig(count=0).validate()


if __name__ == "__main__":
    unittest.main()
