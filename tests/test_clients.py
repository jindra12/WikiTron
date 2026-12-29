import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from wikitron.clients import ChatClient, ClientError, GoogleSearch, HttpRetriever, post_json
from wikitron.config import ClientConfig, RetrieverConfig, SearchConfig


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

    def test_google_search_tool_and_credentials(self):
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "key", "GOOGLE_CX": "cx"}, clear=True), patch(
            "wikitron.clients.get_json",
            return_value={"items": [{"title": "Result", "link": "https://example.test", "snippet": "fact"}]},
        ) as mocked:
            search = GoogleSearch(SearchConfig())
            results = search.search("fact", limit=1)
            self.assertEqual(results[0]["title"], "Result")
            self.assertIn("num=1", mocked.call_args.args[0])
            tool_result = search.execute_tool_call(
                {"function": {"name": "google_search", "arguments": '{"query": "fact"}'}}
            )
            self.assertEqual(tool_result["results"][0]["snippet"], "fact")
            with self.assertRaises(ValueError):
                search.search("fact", limit=0)
        with patch.dict(os.environ, {}, clear=True), patch(
            "wikitron.clients.read_env_file", return_value={}
        ):
            with self.assertRaises(ClientError):
                GoogleSearch(SearchConfig()).validate_credentials()


if __name__ == "__main__":
    unittest.main()
