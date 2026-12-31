import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wikitron.config import RagConfig
from wikitron.graphrag_compat import (
    RAG_REQUEST_HEADER,
    RAG_REQUEST_HEADER_VALUE,
    install_request_header_compat,
)
from wikitron.unobtrusive import (
    has_chat_requests,
    resolve_settings,
    run_supervised,
)


class FakeChild:
    def __init__(self, immediate: bool = False):
        self.immediate = immediate
        self.returncode = None
        self.pid = 12345

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is not None:
            return self.returncode
        if self.immediate:
            self.returncode = 0
            return 0
        raise subprocess.TimeoutExpired("rag", timeout)

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9


class UnobtrusiveTests(unittest.TestCase):
    def test_local_detection_and_explicit_overrides(self):
        local = RagConfig(api_base="http://127.0.0.1:10110/v1")
        settings = resolve_settings(local)
        self.assertTrue(settings["enabled"])
        self.assertEqual(settings["router_url"], "http://127.0.0.1:10110")
        self.assertEqual(settings["yield_seconds"], 120)

        external = RagConfig(api_base="https://api.example.test/v1")
        self.assertFalse(resolve_settings(external)["enabled"])
        enabled_external = resolve_settings(replace(external, unobtrusive=True))
        self.assertTrue(enabled_external["enabled"])
        self.assertEqual(enabled_external["router_url"], "http://127.0.0.1:10110")
        self.assertFalse(resolve_settings(replace(local, unobtrusive=False))["enabled"])

    def test_unobtrusive_validation(self):
        for value in ("yes", 1, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RagConfig(unobtrusive=value).validate()
        for name in ("unobtrusive_yield_seconds", "unobtrusive_poll_seconds"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                RagConfig(**{name: 0}).validate()

    def test_chat_detection_ignores_only_tagged_rag_requests(self):
        rag = {"req_headers": {RAG_REQUEST_HEADER.lower(): RAG_REQUEST_HEADER_VALUE}}
        chat = {"req_headers": {"Authorization": "Bearer secret"}}
        self.assertFalse(has_chat_requests([rag]))
        self.assertTrue(has_chat_requests([chat]))
        self.assertTrue(has_chat_requests([rag, chat]))

    def test_litellm_compat_adds_and_preserves_headers(self):
        def call(**kwargs):
            return kwargs

        fake = SimpleNamespace(
            completion=call,
            acompletion=call,
            embedding=call,
            aembedding=call,
        )
        with patch.dict(sys.modules, {"litellm": fake}):
            install_request_header_compat()
            result = fake.completion(extra_headers={"Existing": "yes"})
        self.assertEqual(result["extra_headers"]["Existing"], "yes")
        self.assertEqual(result["extra_headers"][RAG_REQUEST_HEADER], RAG_REQUEST_HEADER_VALUE)

    def test_supervisor_yields_waits_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            children = []
            responses = iter([
                [],
                [{"req_headers": {}}],
                [],
            ])

            def fake_popen(_command, **_kwargs):
                child = FakeChild(immediate=bool(children))
                children.append(child)
                return child

            def snapshot(_url):
                return next(responses)

            settings = {
                "enabled": True,
                "router_url": "http://router.test",
                "yield_seconds": 0.01,
                "poll_seconds": 0.01,
            }
            result = run_supervised(
                ["rag"],
                cwd=None,
                env={},
                settings=settings,
                workspace=Path(directory),
                snapshot=snapshot,
                popen=fake_popen,
                sleep=time.sleep,
            )
            self.assertEqual(result, 0)
            self.assertEqual(len(children), 2)
            self.assertEqual(children[0].returncode, -15)
            self.assertEqual(children[1].returncode, 0)
            state = (Path(directory) / "unobtrusive.json").read_text(encoding="utf-8")
            self.assertIn('"status": "completed"', state)


if __name__ == "__main__":
    unittest.main()
