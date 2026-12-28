import json
import sys
import unittest

from wikitron.data import chat_example
from wikitron.verifiers import (
    ChatVerifier,
    CommandVerifier,
    answer_from_example,
    build_verification_prompt,
    parse_verdict,
)


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.messages = None

    def complete(self, messages):
        self.messages = messages
        return self.response


class VerifierTests(unittest.TestCase):
    def test_answer_and_prompt(self):
        example = chat_example("question", "answer")
        self.assertEqual(answer_from_example(example), "answer")
        self.assertEqual(answer_from_example({"answer": "top-level"}), "top-level")
        prompt = build_verification_prompt(example, [{"text": "evidence"}])
        self.assertIn("question", prompt)
        self.assertIn("evidence", prompt)
        with self.assertRaises(ValueError):
            answer_from_example({"messages": []})

    def test_parse_verdict(self):
        expected = {"correct": True, "rag_used": False, "evidence_supported": True, "reason": "ok"}
        self.assertEqual(parse_verdict(json.dumps(expected)), expected)
        self.assertEqual(parse_verdict(f"```json\n{json.dumps(expected)}\n```"), expected)
        self.assertEqual(parse_verdict(expected)["reason"], "ok")
        for value in (
            "not json",
            [],
            {"correct": True},
            {"correct": 1, "rag_used": True, "evidence_supported": True},
            {"correct": True, "rag_used": True, "evidence_supported": True, "reason": 1},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_verdict(value)

    def test_chat_verifier(self):
        response = json.dumps({"correct": True, "rag_used": True, "evidence_supported": True})
        client = FakeClient(response)
        result = ChatVerifier(client).verify(chat_example("question", "answer"))
        self.assertTrue(result["correct"])
        self.assertIn("Verify the answer", client.messages[0]["content"])

    def test_command_verifier(self):
        # The command receives one JSON payload and returns one verdict object.
        code = "import sys; sys.stdin.read(); print('{\"correct\": true, \"rag_used\": false, \"evidence_supported\": true}')"
        verifier = CommandVerifier([sys.executable, "-c", code])
        result = verifier.verify(chat_example("question", "answer"))
        self.assertTrue(result["correct"])
        with self.assertRaises(ValueError):
            CommandVerifier([])
        with self.assertRaises(ValueError):
            CommandVerifier([sys.executable], timeout_seconds=0)


if __name__ == "__main__":
    unittest.main()
