import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wikitron.clients import HttpRetriever, RagChatClient
from wikitron.config import CapabilityConfig, MainTrainingConfig, RagConfig, RetrieverConfig, TrainingConfig, load_config
from wikitron.rag_categories import load_run_categories
from wikitron.main_training import (
    MainTrainingStore,
    build_question_generation_prompt,
    grade_answer,
    parse_grade_verdict,
    parse_question_batch,
    run_main_training,
    update_main_training_config,
    _prepare_rag_for_training,
)


class FakeClient:
    def __init__(self, model="model", answer="answer", rag_answer=None):
        self.config = SimpleNamespace(model=model)
        self.answer = answer
        self.rag_answer = rag_answer
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if self.rag_answer is not None and any(
            message.get("role") == "system" and message.get("content") == "Doubt everything"
            for message in messages
        ):
            return self.rag_answer
        return self.answer


class FakeValidator(FakeClient):
    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return json.dumps(
            {
                "examples": [
                    {"prompt": "question one", "answer": "reference one", "category": "test-category"},
                    {"prompt": "question two", "answer": "reference two", "category": "test-category-a"},
                ]
            }
        )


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
    }


class MainTrainingTests(unittest.TestCase):
    def test_parsing_and_defaults(self):
        self.assertEqual(MainTrainingConfig().question_count, 3000)
        self.assertEqual(MainTrainingConfig().regression_std_dev, 2.0)
        examples = parse_question_batch(
            json.dumps(
                {"examples": [{"prompt": "p", "answer": "a", "category": "test-category"}]}
            ),
            1,
        )
        self.assertEqual(examples[0]["category"], "test-category")
        with self.assertRaises(ValueError):
            parse_question_batch('{"examples": []}', 1)
        parsed = parse_grade_verdict(
            '{"rating": 65, "correct": true, "reason": "ok", "sources": ["source"]}'
        )
        self.assertEqual(parsed["rating"], 65)
        with self.assertRaises(ValueError):
            parse_grade_verdict('{"rating": 101, "correct": true}')

    def test_question_categories_are_validated_and_canonicalized(self):
        prompt = build_question_generation_prompt(
            1, 0, weak_areas=("test-category",), categories=("Test Category A", "Test Category B")
        )
        self.assertIn("Use only these Wikipedia categories", prompt)
        examples = parse_question_batch(
            json.dumps({"examples": [{"prompt": "p", "answer": "a", "category": "Category:test category a"}]}),
            1,
            categories=("Test Category A", "Test Category B"),
        )
        self.assertEqual(examples[0]["category"], "Test Category A")
        with self.assertRaisesRegex(ValueError, "not one of"):
            parse_question_batch(
                json.dumps({"examples": [{"prompt": "p", "answer": "a", "category": "Test Category"}]}),
                1,
                categories=("Test Category A", "Test Category B"),
            )

    def test_question_generation_requires_weak_areas(self):
        with self.assertRaisesRegex(ValueError, "weak areas"):
            build_question_generation_prompt(1, 0)

    def test_empty_weak_areas_stop_before_question_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "results.sqlite3"
            config = MainTrainingConfig(
                question_count=1, batch_size=1, database=str(database),
                output_dir=str(root / "output"),
            )
            validator = FakeValidator()
            with self.assertRaisesRegex(ValueError, "weak areas are required"):
                run_main_training(
                    FakeClient("baseline", "base"),
                    FakeClient("candidate", "candidate"),
                    validator,
                    FakeRetriever(),
                    config,
                    agents_policy="Doubt everything",
                )
            self.assertEqual(validator.calls, [])
            self.assertFalse(database.exists())

    def test_rag_client_retrieves_and_adds_policy(self):
        tested = FakeClient()
        retriever = FakeRetriever()
        client = RagChatClient(tested, retriever, policy="Doubt everything")
        self.assertEqual(client.complete([{"role": "user", "content": "basic fact"}]), "answer")
        messages = tested.calls[0][0]
        self.assertEqual(messages[0]["content"], "Doubt everything")
        self.assertIn("Wikipedia evidence", messages[1]["content"])
        self.assertEqual(retriever.calls, [("basic fact", 3)])

    def test_grade_answer_uses_validator_api(self):
        validator = FakeClient(
            answer=json.dumps(
                {"rating": 80, "correct": True, "reason": "ok", "sources": []}
            )
        )
        result = grade_answer(
            validator,
            {"prompt": "question", "answer": "reference", "category": "test-category"},
            "answer",
            run="baseline",
        )
        self.assertEqual(result["rating"], 80)
        messages = validator.calls[0][0]
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("reputable source", messages[0]["content"])
        self.assertIn("internet", messages[0]["content"])
        self.assertEqual(messages[1]["role"], "user")

    def test_run_categories_are_persisted_and_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "results.sqlite3"
            with MainTrainingStore(database) as store:
                run_id = store.start_run(
                    question_count=1, baseline_model="base", candidate_model="candidate",
                    validator_model="validator", categories=("Test Category A", "Test Category B"),
                )
                self.assertEqual(
                    json.loads(store.get_run(run_id)["categories"]), ["Test Category A", "Test Category B"]
                )
            self.assertEqual(load_run_categories(database, run_id), ("Test Category A", "Test Category B"))

    def test_http_retriever_prepares_budgeted_rag(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = RagConfig(root=str(root / "rag"), rag_time_budget_hours=24)
            database = root / "results.sqlite3"
            with patch("wikitron.rag.initialize_rag") as initialize:
                _prepare_rag_for_training(
                    HttpRetriever(RetrieverConfig()),
                    config,
                    str(root / "rag" / "small"),
                    object(),
                    database,
                    "tested-model",
                )
            initialize.assert_called_once()
            args, kwargs = initialize.call_args
            self.assertEqual(args[0].root, str(root / "rag"))
            self.assertEqual(args[0].size, "small")
            self.assertEqual(kwargs["category_database"], database)
            self.assertEqual(kwargs["category_model"], "tested-model")
            with patch("wikitron.rag.initialize_rag") as initialize:
                _prepare_rag_for_training(
                    object(), config, str(root / "rag" / "small"), object(), database, "tested-model"
                )
            initialize.assert_not_called()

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
            model = root / "model.gguf"
            trainer = root / "trainer"
            model.write_text("model", encoding="utf-8")
            trainer.write_text("trainer", encoding="utf-8")
            training_config = TrainingConfig(
                model_path=str(model),
                trainer_path=str(trainer),
                output_prefix=str(root / "adapter"),
            )
            regression = {"run_id": 99, "passed": True, "threshold": 61}
            progress = []
            with patch(
                "wikitron.main_training.grade_answer",
                side_effect=[verdict(60), verdict(80), verdict(90), verdict(100)],
            ), patch(
                "wikitron.main_training.run_capability_workflow", return_value=regression
            ) as regression_run, patch(
                "wikitron.main_training.train", return_value=Path("adapter")
            ) as train_run:
                result = run_main_training(
                    FakeClient("baseline", "base answer", rag_answer="rag answer"),
                    FakeClient("candidate", "candidate answer", rag_answer="candidate rag answer"),
                    FakeValidator(),
                    FakeRetriever(),
                    config,
                    capability_config=CapabilityConfig(count=1, database=str(database)),
                    training_config=training_config,
                    agents_policy="Doubt everything",
                    initial_weak_areas=("test-category",),
                    stage_callback=lambda stage, status, details: progress.append((stage, status, details)),
                )
            self.assertTrue(result["passed"])
            self.assertTrue(any(
                stage == "generate" and (details or {}).get("completed") == 2
                for stage, _, details in progress
            ))
            self.assertTrue(any(
                stage == "answer" and (details or {}).get("completed") == 2
                for stage, _, details in progress
            ))
            self.assertEqual(result["improvement_threshold"], 95)
            self.assertEqual(regression_run.call_args.kwargs["regression_std_dev"], 2.0)
            train_run.assert_called_once()
            self.assertEqual(
                train_run.call_args.args[0].data_path,
                str(root / "output" / "train.jsonl"),
            )
            training_rows = [
                json.loads(line)
                for line in (root / "output" / "train.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(training_rows), 2)
            self.assertIn("base answer", training_rows[0]["messages"][1]["content"])
            self.assertEqual(training_rows[0]["messages"][-1]["content"], "rag answer")
            self.assertNotEqual(training_rows[0]["messages"][-1]["content"], "reference one")
            with sqlite3.connect(database) as connection:
                run = connection.execute(
                    "SELECT status, passed, regression_run_id, regression_passed, "
                    "candidate_model, agents_policy FROM main_training_runs"
                ).fetchone()
                rows = connection.execute(
                    "SELECT baseline_rating, candidate_rating, candidate_evidence_json "
                    "FROM main_training_results ORDER BY prompt_index"
                ).fetchall()
            self.assertEqual(run, ("completed", 1, 99, 1, "candidate", "Doubt everything"))
            self.assertEqual([row[:2] for row in rows], [(60, 90), (80, 100)])
            self.assertTrue(all(row[2] for row in rows))
            self.assertTrue((root / "output" / "baseline.jsonl").exists())

    def test_improvement_failure_skips_training_and_regression(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "results.sqlite3"
            config = MainTrainingConfig(
                question_count=1,
                batch_size=1,
                database=str(database),
                output_dir=str(root / "output"),
            )
            model = root / "model.gguf"
            trainer = root / "trainer"
            model.write_text("model", encoding="utf-8")
            trainer.write_text("trainer", encoding="utf-8")
            training_config = TrainingConfig(
                model_path=str(model),
                trainer_path=str(trainer),
                output_prefix=str(root / "adapter"),
            )
            with patch(
                "wikitron.main_training.grade_answer",
                side_effect=[verdict(50), verdict(40)],
            ), patch("wikitron.main_training.run_capability_workflow") as regression_run, patch(
                "wikitron.main_training.train"
            ) as train_run:
                with patch(
                    "wikitron.main_training.parse_question_batch",
                    return_value=[{"prompt": "p", "answer": "a", "category": "test-category"}],
                ):
                    result = run_main_training(
                        FakeClient("baseline", "base"),
                        FakeClient("candidate", "candidate"),
                        FakeValidator(),
                        FakeRetriever(),
                        config,
                        training_config=training_config,
                        agents_policy="Doubt everything",
                        initial_weak_areas=("test-category",),
                    )
            self.assertFalse(result["passed"])
            self.assertIsNone(result["regression"])
            regression_run.assert_not_called()
            train_run.assert_not_called()
            self.assertFalse((root / "output" / "train.jsonl").exists())
            with sqlite3.connect(database) as connection:
                status = connection.execute("SELECT status FROM main_training_runs").fetchone()[0]
            self.assertEqual(status, "stopped")

    def test_paused_run_resumes_same_sqlite_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "results.sqlite3"
            config = MainTrainingConfig(
                question_count=1, batch_size=1, database=str(database),
                output_dir=str(root / "output"),
            )
            item = {"prompt": "p", "answer": "a", "category": "test-category"}
            with patch("wikitron.main_training.complete_batch", return_value=[item]), patch(
                "wikitron.main_training.grade_answer", return_value=verdict(60)
            ), patch("wikitron.main_training.time.time", side_effect=[0, 0, 0, 100]):
                paused = run_main_training(
                    FakeClient("baseline", "base"), FakeClient("candidate", "candidate"),
                    FakeValidator(), FakeRetriever(), config,
                    agents_policy="Doubt everything", deadline=100,
                    initial_weak_areas=("test-category",),
                )
            self.assertTrue(paused["paused"])
            self.assertEqual(paused["stage"], "answer")
            with patch("wikitron.main_training.grade_answer", return_value=verdict(90)), patch(
                "wikitron.main_training.run_capability_workflow",
                return_value={"run_id": 99, "passed": True, "threshold": 60},
            ):
                finished = run_main_training(
                    FakeClient("baseline", "base", rag_answer="rag"),
                    FakeClient("candidate", "candidate", rag_answer="rag"),
                    FakeValidator(), FakeRetriever(), config,
                    agents_policy="Doubt everything", resume_run_id=paused["run_id"],
                )
            self.assertEqual(finished["run_id"], paused["run_id"])
            self.assertTrue(finished["passed"])
            with sqlite3.connect(database) as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM main_training_runs").fetchone()[0], 1)
                self.assertEqual(
                    connection.execute("SELECT candidate_answer FROM main_training_results").fetchone()[0],
                    "rag",
                )

    def test_regression_resume_does_not_retrain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "results.sqlite3"
            config = MainTrainingConfig(
                question_count=1, batch_size=1, database=str(database),
                output_dir=str(root / "output"),
            )
            model = root / "model.gguf"
            trainer = root / "trainer"
            model.write_text("model", encoding="utf-8")
            trainer.write_text("trainer", encoding="utf-8")
            training_config = TrainingConfig(
                model_path=str(model), trainer_path=str(trainer),
                output_prefix=str(root / "adapter"),
            )
            item = {"prompt": "p", "answer": "a", "category": "test-category"}
            with patch("wikitron.main_training.complete_batch", return_value=[item]), patch(
                "wikitron.main_training.grade_answer", side_effect=[verdict(60), verdict(90)]
            ), patch("wikitron.main_training.train", return_value=Path("adapter")), patch(
                "wikitron.main_training.run_capability_workflow",
                return_value={"run_id": 99, "paused": True},
            ):
                paused = run_main_training(
                    FakeClient("baseline", "base"), FakeClient("candidate", "candidate", rag_answer="rag"),
                    FakeValidator(), FakeRetriever(), config,
                    training_config=training_config, agents_policy="Doubt everything",
                    initial_weak_areas=("test-category",),
                )
            self.assertEqual(paused["stage"], "regression")
            with patch("wikitron.main_training.train") as train_run, patch(
                "wikitron.main_training.run_capability_workflow",
                return_value={"run_id": 99, "passed": True, "threshold": 60},
            ) as regression_run:
                finished = run_main_training(
                    FakeClient("baseline", "base"), FakeClient("candidate", "candidate", rag_answer="rag"),
                    FakeValidator(), FakeRetriever(), config,
                    training_config=training_config, agents_policy="Doubt everything",
                    resume_run_id=paused["run_id"],
                )
            self.assertTrue(finished["passed"])
            train_run.assert_not_called()
            self.assertEqual(regression_run.call_args.kwargs["resume_run_id"], 99)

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
