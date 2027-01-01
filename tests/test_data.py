import tempfile
import unittest
from pathlib import Path

from wikitron.data import (
    chat_example,
    prompt_from_example,
    read_jsonl,
    split_examples,
    validate_example,
    write_jsonl,
)


class DataTests(unittest.TestCase):
    def test_chat_example_and_validation(self):
        example = chat_example("question", "answer", category="test-category-a", source="training", policy="policy")
        self.assertEqual(example["messages"][0]["role"], "system")
        self.assertEqual(example["category"], "test-category-a")
        validate_example(example)
        validate_example({"text": "plain"})
        for invalid in (
            {},
            {"messages": []},
            {"messages": [{"content": "missing role"}]},
            {"messages": [{"role": "user"}]},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_example(invalid)
        with self.assertRaises(ValueError):
            chat_example("", "answer")
        with self.assertRaises(ValueError):
            chat_example("prompt", "")

    def test_jsonl_round_trip_and_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "data.jsonl"
            example = chat_example("question", "answer")
            write_jsonl(path, [example])
            self.assertEqual(read_jsonl(path), [example])
            path.write_text("\nnot json\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                read_jsonl(path)

    def test_split_and_prompt_extraction(self):
        examples = [{"text": str(index)} for index in range(6)]
        parts = split_examples(examples, base_size=1, training_size=2, validation_size=3)
        self.assertEqual([len(parts[key]) for key in parts], [1, 2, 3])
        self.assertEqual(prompt_from_example(examples[0]), "0")
        chat = chat_example("question", "answer")
        self.assertEqual(prompt_from_example(chat), "question")
        with self.assertRaises(ValueError):
            split_examples(examples, base_size=2, training_size=2, validation_size=3)
        with self.assertRaises(ValueError):
            split_examples(examples, base_size=-1, training_size=2, validation_size=3)
        with self.assertRaises(ValueError):
            prompt_from_example({"messages": [{"role": "assistant", "content": "answer"}]})
        with self.assertRaises(ValueError):
            prompt_from_example({"text": 1})


if __name__ == "__main__":
    unittest.main()
