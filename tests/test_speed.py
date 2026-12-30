import unittest
from unittest.mock import patch

from wikitron.speed import collect_speed, complete_with_speed


class _Client:
    def __init__(self):
        self.last_completion_tokens = 12

    def complete(self, messages, **kwargs):
        return "answer"


class SpeedTests(unittest.TestCase):
    def test_completion_capture_includes_duration_and_tokens(self):
        with patch("wikitron.speed.time.perf_counter", side_effect=[10.0, 12.5]):
            answer, speed = complete_with_speed(_Client(), [{"role": "user", "content": "question"}], prefix="baseline")
        self.assertEqual(answer, "answer")
        self.assertEqual(speed["baseline_duration_seconds"], 2.5)
        self.assertEqual(speed["baseline_completion_tokens"], 12)
        self.assertIsNone(speed["baseline_retrieval_seconds"])

    def test_published_phases_aggregate_measurements(self):
        results = [
            {
                "baseline_duration_seconds": 2.0,
                "baseline_completion_tokens": 20,
                "candidate_duration_seconds": 4.0,
                "candidate_completion_tokens": 40,
                "candidate_retrieval_seconds": 1.0,
            },
            {
                "baseline_duration_seconds": 4.0,
                "baseline_completion_tokens": 40,
                "candidate_duration_seconds": 6.0,
                "candidate_completion_tokens": 60,
                "candidate_retrieval_seconds": 2.0,
            },
        ]
        regression = [{
            "candidate_duration_seconds": 3.0,
            "candidate_completion_tokens": 30,
            "candidate_retrieval_seconds": 0.5,
        }]
        speed = collect_speed(results, regression)
        self.assertEqual(speed["baseline"]["mean_seconds_per_prompt"], 3.0)
        self.assertEqual(speed["baseline"]["tokens_per_second"], 10.0)
        self.assertEqual(speed["agents_rag"]["mean_seconds_per_prompt"], 5.0)
        self.assertEqual(speed["agents_rag"]["retrieval"]["mean_seconds_per_prompt"], 1.5)
        self.assertEqual(speed["lora"]["tokens_per_second"], 10.0)
        self.assertEqual(speed["lora"]["retrieval"]["prompts"], 1)

    def test_missing_measurements_are_explicit(self):
        speed = collect_speed([], [])
        self.assertEqual(speed["baseline"], {"status": "not_measured"})
        self.assertEqual(speed["agents_rag"], {"status": "not_measured"})
        self.assertEqual(speed["lora"], {"status": "not_measured"})


if __name__ == "__main__":
    unittest.main()
