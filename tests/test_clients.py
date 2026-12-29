import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from wikitron.clients import ChatClient, ClientError, HttpRetriever, post_json
from wikitron.config import ClientConfig, RetrieverConfig


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


class ClientTests(unittest.TestCase):
    def test_post_json_success_and_auth(self):
        with patch("wikitron.clients.urlopen", return_value=FakeResponse(b'{"ok": true}')) as mocked:
            result = post_json("http://example.test", {"x": 1}, api_key="secret")
            self.assertEqual(result, {"ok": True})
            request = mocked.call_args.args[0]
            self.assertEqual(request.get_header("Authorization"), "Bearer secret")
            self.assertEqual(json.loads(request.data), {"x": 1})

    def test_post_json_errors(self):
        error = HTTPError("http://example.test", 400, "bad", None, io.BytesIO(b"bad request"))
        with patch("wikitron.clients.urlopen", side_effect=error), self.assertRaises(ClientError):
            post_json("http://example.test", {})
        for side_effect in (URLError("offline"), TimeoutError("slow")):
            with self.subTest(side_effect=side_effect), patch("wikitron.clients.urlopen", side_effect=side_effect), self.assertRaises(ClientError):
                post_json("http://example.test", {})
        with patch("wikitron.clients.urlopen", return_value=FakeResponse(b"not json")), self.assertRaises(ClientError):
            post_json("http://example.test", {})

    def test_chat_client(self):
        config = ClientConfig(api_key_env="")
        client = ChatClient(config)
        response = {"choices": [{"message": {"content": "answer"}}]}
        with patch("wikitron.clients.post_json", return_value=response) as mocked:
            self.assertEqual(client.complete([{"role": "user", "content": "hi"}]), "answer")
            self.assertEqual(mocked.call_args.args[1]["model"], config.model)
        for bad_response in ({}, {"choices": []}, {"choices": [{"message": {"content": 1}}]}):
            with self.subTest(bad_response=bad_response), patch("wikitron.clients.post_json", return_value=bad_response), self.assertRaises(ClientError):
                client.complete([])

    def test_chat_client_can_omit_max_tokens(self):
        client = ChatClient(ClientConfig(max_tokens=512, api_key_env=""))
        response = {"choices": [{"message": {"content": "answer"}}]}
        with patch("wikitron.clients.post_json", return_value=response) as mocked:
            client.complete([], max_tokens=None)
            self.assertNotIn("max_tokens", mocked.call_args.args[1])
            client.complete([])
            self.assertEqual(mocked.call_args.args[1]["max_tokens"], 512)

    def test_http_retriever(self):
        retriever = HttpRetriever(RetrieverConfig())
        with patch("wikitron.clients.post_json", return_value={"results": [{"text": "evidence"}]}):
            self.assertEqual(retriever.search("query"), [{"text": "evidence"}])
        with patch("wikitron.clients.post_json", return_value=[{"text": "evidence"}]):
            self.assertEqual(len(retriever.search("query")), 1)
        with patch("wikitron.clients.post_json", return_value={}), self.assertRaises(ClientError):
            retriever.search("query")
        with self.assertRaises(ValueError):
            retriever.search("")
        with self.assertRaises(ValueError):
            retriever.search("query", limit=0)


if __name__ == "__main__":
    unittest.main()
