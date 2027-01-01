import json
import unittest

from wikitron.config import DatasetConfig
from wikitron.data import chat_example
from wikitron.pipeline import (
    AGENTS_POLICY,
    build_generation_prompt,
    ensure_disjoint,
    evaluate_dataset,
    extract_json_object,
    generate_dataset,
    generate_datasets,
    parse_generated_example,
)


class FakeClient:
    def __init__(self):
        self.calls = []

    def complete(self, messages):
        self.calls.append(messages)
        number = len(self.calls)
        return json.dumps({"prompt": f"prompt {number}", "answer": f"answer {number}"})


class FakeVerifier:
    def verify(self, example, evidence=()):
        return {"correct": True, "rag_used": bool(evidence), "evidence_supported": True, "reason": "ok"}


class FakeRetriever:
    def search(self, query, *, limit=5):
        return [{"text": query, "limit": limit}]


class PipelineTests(unittest.TestCase):
    def config(self, **values):
        defaults = {"base_prompt_set_size": 1, "training_set_size": 2, "final_validation_set_size": 1, "topics": ("one", "two")}
        defaults.update(values)
        return DatasetConfig(**defaults)

    def test_generation_prompt_and_json_parsing(self):
        self.assertIn("evaluator", build_generation_prompt("topic", 1, adaptive=True))
        with self.assertRaises(ValueError):
            build_generation_prompt("", 1)
        self.assertEqual(extract_json_object('```json\n{"prompt":"p","answer":"a"}\n```'), {"prompt": "p", "answer": "a"})
        self.assertEqual(extract_json_object('prefix {"prompt":"p","answer":"a"} suffix'), {"prompt": "p", "answer": "a"})
        self.assertEqual(parse_generated_example('{"prompt":"p","answer":"a"}'), {"prompt": "p", "answer": "a"})
        for text in ("no json", "[]", '{"prompt":"p"}', '{"prompt":"","answer":"a"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_generated_example(text)

    def test_generate_dataset_and_disjointness(self):
        client = FakeClient()
        examples = generate_dataset(client, self.config(), 2, source="training", policy=AGENTS_POLICY)
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0]["messages"][0]["content"], AGENTS_POLICY)
        ensure_disjoint({"training": examples})
        with self.assertRaises(ValueError):
            ensure_disjoint({"one": examples[:1], "two": examples[:1]})
        with self.assertRaises(ValueError):
            generate_dataset(client, self.config(), -1, source="training")

    def test_generate_all_datasets(self):
        datasets = generate_datasets(FakeClient(), self.config())
        self.assertEqual({key: len(value) for key, value in datasets.items()}, {"regression": 1, "training": 2, "final_validation": 1})
        ensure_disjoint(datasets)

    def test_evaluate_dataset(self):
        examples = [chat_example("question", "answer", category="test-category-a")]
        results = evaluate_dataset(FakeVerifier(), examples, FakeRetriever())
        self.assertTrue(results[0]["rag_used"])
        self.assertEqual(results[0]["category"], "test-category-a")
        results = evaluate_dataset(FakeVerifier(), examples)
        self.assertFalse(results[0]["rag_used"])


if __name__ == "__main__":
    unittest.main()
