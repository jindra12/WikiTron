import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wikitron.clients import ChatClient
from wikitron.config import ClientConfig, load_config
from wikitron.validator import main, update_verifier_config, validate_connection


class ValidatorTests(unittest.TestCase):
    def test_verifier_config_update_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text(
                "[datasets]\nbase_prompt_set_size = 2\n\n"
                "[verifier]\nurl = \"http://old.test/v1\"\nmodel = \"old\"\n\n"
                "[training]\nepochs = 1\n",
                encoding="utf-8",
            )
            settings = ClientConfig(
                url="http://new.test/v1",
                model="chonk",
                api_key_env="WIKITRON_VALIDATOR_API_KEY",
                reasoning_effort="high",
                max_tokens=32,
                temperature=0.0,
                timeout_seconds=120.0,
            )
            self.assertTrue(update_verifier_config(path, settings))
            first = path.read_text(encoding="utf-8")
            self.assertFalse(update_verifier_config(path, settings))
            self.assertEqual(path.read_text(encoding="utf-8"), first)
            loaded = load_config(path)
            self.assertEqual(loaded.verifier.model, "chonk")
            self.assertEqual(loaded.verifier.reasoning_effort, "high")
            self.assertEqual(loaded.datasets.base_prompt_set_size, 2)
            self.assertEqual(loaded.training.epochs, 1)

    def test_connection_success_uses_openai_parameters(self):
        settings = ClientConfig(
            url="http://validator.test/v1",
            model="chonk",
            reasoning_effort="low",
            max_tokens=32,
            temperature=0.0,
            timeout_seconds=12.0,
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Hello"))]
        )
        with patch("wikitron.validator.OpenAI") as client_type:
            client_type.return_value.chat.completions.create.return_value = response
            result = validate_connection(settings, "secret")
        self.assertTrue(result["passed"])
        self.assertGreaterEqual(result["seconds"], 0)
        client_type.assert_called_once_with(
            api_key="secret", base_url=settings.url, timeout=settings.timeout_seconds
        )
        parameters = client_type.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(parameters["model"], "chonk")
        self.assertEqual(parameters["reasoning_effort"], "low")
        self.assertEqual(parameters["temperature"], 0.0)
        self.assertEqual(parameters["max_tokens"], 32)

    def test_connection_rejects_inexact_answer_and_request_errors(self):
        settings = ClientConfig(url="http://validator.test/v1", model="chonk")
        for content in ("Hello!", "Hello\n", None):
            response = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )
            with self.subTest(content=content), patch("wikitron.validator.OpenAI") as client_type:
                client_type.return_value.chat.completions.create.return_value = response
                result = validate_connection(settings, "secret")
            self.assertFalse(result["passed"])
            self.assertIn("seconds", result)
        with patch("wikitron.validator.OpenAI") as client_type:
            client_type.return_value.chat.completions.create.side_effect = RuntimeError("offline")
            result = validate_connection(settings, "secret")
        self.assertFalse(result["passed"])
        self.assertIn("offline", result["error"])

    def test_noninteractive_main_saves_credentials_and_reports_latency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = io.StringIO()
            with patch(
                "wikitron.validator.validate_connection",
                return_value={"passed": True, "seconds": 1.25, "content": "Hello"},
            ), redirect_stdout(output):
                status = main(
                    [
                        "--non-interactive",
                        "--url",
                        "http://validator.test/v1",
                        "--api-key",
                        "secret",
                        "--model",
                        "chonk",
                        "--reasoning-effort",
                        "low",
                        "--config",
                        str(root / "config.toml"),
                        "--env-file",
                        str(root / ".env"),
                    ]
                )
            self.assertEqual(status, 0)
            self.assertIn("1.25s", output.getvalue())
            self.assertIn("WIKITRON_VALIDATOR_API_KEY=secret", (root / ".env").read_text())
            self.assertEqual(load_config(root / "config.toml").verifier.model, "chonk")

    def test_main_reports_connection_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            errors = io.StringIO()
            with patch(
                "wikitron.validator.validate_connection",
                return_value={"passed": False, "seconds": 2.5, "error": "expected exactly 'Hello'"},
            ), redirect_stdout(io.StringIO()), redirect_stderr(errors):
                status = main(
                    [
                        "--non-interactive",
                        "--api-key",
                        "secret",
                        "--config",
                        str(root / "config.toml"),
                        "--env-file",
                        str(root / ".env"),
                    ]
                )
            self.assertEqual(status, 1)
            self.assertIn("failed after 2.50s", errors.getvalue())

    def test_chat_client_accepts_base_and_full_chat_urls(self):
        response = {"choices": [{"message": {"content": "answer"}}]}
        for url, expected in (
            ("http://validator.test/v1", "http://validator.test/v1/chat/completions"),
            ("http://validator.test/v1/chat/completions", "http://validator.test/v1/chat/completions"),
        ):
            with self.subTest(url=url), patch("wikitron.clients.post_json", return_value=response) as mocked:
                ChatClient(ClientConfig(url=url, api_key_env="")).complete([])
            self.assertEqual(mocked.call_args.args[0], expected)

    def test_chat_client_sends_reasoning_and_dotenv_key(self):
        config = ClientConfig(
            api_key_env="WIKITRON_VALIDATOR_API_KEY", reasoning_effort="high"
        )
        response = {"choices": [{"message": {"content": "answer"}}]}
        with patch.dict(os.environ, {}, clear=True), patch(
            "wikitron.clients.read_env_file",
            return_value={"WIKITRON_VALIDATOR_API_KEY": "secret"},
        ), patch("wikitron.clients.post_json", return_value=response) as mocked:
            self.assertEqual(ChatClient(config).complete([]), "answer")
        self.assertEqual(mocked.call_args.args[1]["reasoning_effort"], "high")
        self.assertEqual(mocked.call_args.kwargs["api_key"], "secret")


if __name__ == "__main__":
    unittest.main()
