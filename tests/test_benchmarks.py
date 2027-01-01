import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wikitron.benchmarks import (
    run_aa_omniscience,
    run_external_benchmark,
    run_prepublish,
    select_aa_benchmark_questions,
    write_benchmark_outputs,
)


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return next(self.responses)


class BenchmarkTests(unittest.TestCase):
    def test_aa_metrics_and_graph_include_parameterized_model(self):
        questions = [
            {"question": "Capital?", "answer": "Paris", "question_id": "1"},
            {"question": "Ocean?", "answer": "Atlantic", "question_id": "2"},
            {"question": "Unknown?", "answer": "Nothing", "question_id": "3"},
        ]
        client = FakeClient(["Paris", "wrong", "I do not know"])
        validator = FakeClient([
            json.dumps({"outcome": "correct", "rating": 100, "reason": "ok", "sources": []}),
            json.dumps({"outcome": "incorrect", "rating": 0, "reason": "wrong", "sources": []}),
            json.dumps({"outcome": "abstained", "rating": 0, "reason": "unknown", "sources": []}),
        ])
        result = run_aa_omniscience(
            client, validator, questions, model_name="jindra12/Custom-Model",
            input_model="models/custom.gguf",
            leaderboard=[{"model_name": "Other Model", "score": 50}], comparison_count=1,
        )
        self.assertEqual(result["model_name"], "jindra12/Custom-Model")
        self.assertEqual(result["score"], 0)
        self.assertAlmostEqual(result["metrics"]["accuracy_percent"], 100 / 3)
        self.assertEqual(result["metrics"]["hallucination_rate_percent"], 50)
        self.assertTrue(all(call[1]["max_tokens"] is None for call in client.calls))
        self.assertIn("better to abstain", client.calls[0][0][0]["content"])
        with tempfile.TemporaryDirectory() as directory:
            artifacts = write_benchmark_outputs([result], directory)
            graph = Path(artifacts["graphs"][0]).read_text(encoding="utf-8")
            self.assertIn("jindra12/Custom-Model", graph)
            self.assertIn("Other Model", graph)
            self.assertTrue(Path(artifacts["results_path"]).is_file())

    def test_prepublish_is_repeatable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "aa.csv"
            dataset.write_text(
                "question_id,question,answer\n1,Capital?,Paris\n2,Ocean?,Atlantic\n",
                encoding="utf-8",
            )
            output = root / "out"
            def run():
                with patch(
                    "wikitron.benchmarks.fetch_aa_omniscience_leaderboard",
                    side_effect=AssertionError("offline run contacted the leaderboard"),
                ):
                    return run_prepublish(
                        client=FakeClient(["Paris", "Atlantic"]),
                        validator_client=FakeClient([
                            json.dumps({"outcome": "correct", "rating": 100}),
                            json.dumps({"outcome": "correct", "rating": 100}),
                        ]),
                        model_name="jindra12/Repeatable-Model", input_model="models/repeatable.gguf",
                        output_dir=output, dataset=dataset, comparison_count=0,
                    )
            first = run()
            first_results = Path(first["results_path"]).read_bytes()
            first_graph = Path(first["graphs"][0]).read_bytes()
            second = run()
            self.assertEqual(first_results, Path(second["results_path"]).read_bytes())
            self.assertEqual(first_graph, Path(second["graphs"][0]).read_bytes())
            self.assertIn("jindra12/Repeatable-Model", first_graph.decode("utf-8"))

    def test_category_selection_filters_aa_topics(self):
        questions = [
            {"question_id": "1", "question": "q1", "answer": "a1", "domain": "Test Domain", "subtopic": "Test Subtopic"},
            {"question_id": "2", "question": "q2", "answer": "a2", "domain": "Test Domain B", "subtopic": "Test Subtopic B"},
        ]
        validator = FakeClient([json.dumps({"topics": [{"domain": "Test Domain", "subtopic": "Test Subtopic"}]})])
        selected, metadata = select_aa_benchmark_questions(
            questions, ("Test Category A",), validator, source="local.csv"
        )
        self.assertEqual([item["question_id"] for item in selected], ["1"])
        self.assertEqual(metadata["categories"], ["Test Category A"])
        self.assertEqual(metadata["topics"][0]["domain"], "Test Domain")
        self.assertIn("Test Category A", validator.calls[0][0][-1]["content"])

    def test_external_aa_command_receives_model_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "harness.py"
            script.write_text(
                "import json, sys\n"
                "print(json.dumps({'score': 42, 'input': sys.argv[1], 'comparisons': "
                "[{'model_name': 'Other', 'score': 10}]}))\n",
                encoding="utf-8",
            )
            result = run_external_benchmark(
                f"{sys.executable} {script} {{model_name}}", model_name="jindra12/External-Model",
                input_model="models/external.gguf", output_dir=root / "out",
            )
            self.assertEqual(result["harness"]["input"], "jindra12/External-Model")
            self.assertEqual(result["score"], 42)
            self.assertEqual(result["comparisons"][-1]["model_name"], "jindra12/External-Model")


if __name__ == "__main__":
    unittest.main()
