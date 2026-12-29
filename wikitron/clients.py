"""Small OpenAI-compatible HTTP clients with no third-party dependencies."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .config import ClientConfig, RetrieverConfig, SearchConfig
from .env import read_env_file


class ClientError(RuntimeError):
    """An HTTP response was unavailable or had an unexpected shape."""


def _chat_completions_url(url: str) -> str:
    normalized = url.rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized
    return f"{normalized}/chat/completions"


def post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    api_key: str | None = None,
    timeout_seconds: float = 30.0,
) -> Any:
    """POST JSON and decode the response, including useful HTTP errors."""

    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise ClientError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise ClientError(f"could not reach {url}: {exc}") from exc
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ClientError(f"invalid JSON response from {url}") from exc


class ChatClient:
    """Generate text through an OpenAI-compatible chat endpoint."""

    def __init__(self, config: ClientConfig):
        self.config = config

    def complete_message(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> Mapping[str, Any]:
        payload = {
            "model": self.config.model,
            "messages": list(messages),
            "max_tokens": max_tokens or self.config.max_tokens,
            "temperature": self.config.temperature if temperature is None else temperature,
        }
        if tools is not None:
            payload["tools"] = list(tools)
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        api_key = ""
        if self.config.api_key_env:
            api_key = os.environ.get(self.config.api_key_env, "")
            if not api_key:
                env_path = Path(__file__).resolve().parent.parent / ".env"
                api_key = read_env_file(env_path).get(self.config.api_key_env, "")
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort
        response = post_json(
            _chat_completions_url(self.config.url),
            payload,
            api_key=api_key,
            timeout_seconds=self.config.timeout_seconds,
        )
        try:
            message = response["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ClientError("chat response has no choices[0].message") from exc
        if not isinstance(message, Mapping):
            raise ClientError("chat response message is not an object")
        return message

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        message = self.complete_message(
            messages, max_tokens=max_tokens, temperature=temperature
        )
        content = message.get("content")
        if not isinstance(content, str):
            raise ClientError("chat response content is not a string")
        return content


class HttpRetriever:
    """Retrieve evidence from a configurable vector-RAG HTTP endpoint."""

    def __init__(self, config: RetrieverConfig):
        self.config = config

    def search(self, query: str, *, limit: int = 5) -> list[Any]:
        if not query.strip() or limit <= 0:
            raise ValueError("query and limit must be positive")
        response = post_json(
            self.config.url,
            {"query": query, "limit": limit},
            timeout_seconds=self.config.timeout_seconds,
        )
        results = response.get("results") if isinstance(response, Mapping) else response
        if not isinstance(results, list):
            raise ClientError("retriever response must be a list or contain results")
        return results


def get_json(
    url: str,
    *,
    api_key: str | None = None,
    timeout_seconds: float = 30.0,
) -> Any:
    """GET a JSON endpoint with the same error reporting as chat requests."""

    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, headers=headers, method="GET")
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise ClientError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise ClientError(f"could not reach {url}: {exc}") from exc
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ClientError(f"invalid JSON response from {url}") from exc


class GoogleSearch:
    """Google Custom Search JSON API exposed as a validator tool."""

    def __init__(self, config: SearchConfig):
        self.config = config
        config.validate()

    def _credential(self, name: str) -> str:
        value = os.environ.get(name, "")
        if value:
            return value
        env_path = Path(__file__).resolve().parent.parent / ".env"
        return read_env_file(env_path).get(name, "")

    def validate_credentials(self) -> tuple[str, str]:
        api_key = self._credential(self.config.api_key_env)
        cx = self._credential(self.config.cx_env)
        if not api_key or not cx:
            raise ClientError(
                f"Google Custom Search requires {self.config.api_key_env} and {self.config.cx_env}"
            )
        return api_key, cx

    def search(self, query: str, *, limit: int | None = None) -> list[dict[str, str]]:
        if not query.strip():
            raise ValueError("Google search query cannot be empty")
        count = self.config.results if limit is None else limit
        if count <= 0:
            raise ValueError("Google search result count must be positive")
        api_key, cx = self.validate_credentials()
        url = f"{self.config.endpoint}?{urlencode({'key': api_key, 'cx': cx, 'q': query, 'num': count})}"
        response = get_json(url, timeout_seconds=self.config.timeout_seconds)
        items = response.get("items", []) if isinstance(response, Mapping) else None
        if not isinstance(items, list):
            raise ClientError("Google search response must contain an items list")
        results = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            results.append(
                {
                    "title": str(item.get("title", "")),
                    "link": str(item.get("link", "")),
                    "snippet": str(item.get("snippet", "")),
                }
            )
        return results

    def tool_definition(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "google_search",
                "description": "Look up current facts and sources on Google.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        }

    def execute_tool_call(self, call: Mapping[str, Any]) -> dict[str, Any]:
        function = call.get("function", {})
        if not isinstance(function, Mapping) or function.get("name") != "google_search":
            raise ClientError("validator requested an unknown tool")
        raw_arguments = function.get("arguments", "{}")
        if isinstance(raw_arguments, Mapping):
            arguments = raw_arguments
        else:
            try:
                arguments = json.loads(raw_arguments)
            except (json.JSONDecodeError, TypeError) as exc:
                raise ClientError("google_search tool arguments are not valid JSON") from exc
        if not isinstance(arguments, Mapping) or not isinstance(arguments.get("query"), str):
            raise ClientError("google_search tool requires a string query")
        return {"results": self.search(arguments["query"], limit=self.config.results)}


class ToolCallingChatClient:
    """Run OpenAI-compatible tool calls until the validator returns text."""

    def __init__(
        self,
        client: ChatClient,
        tools: Sequence[Mapping[str, Any]],
        tool_handler,
        *,
        max_rounds: int = 8,
    ):
        if not tools or max_rounds <= 0:
            raise ValueError("tool calling requires tools and a positive round limit")
        self.client = client
        self.config = client.config
        self.tools = list(tools)
        self.tool_handler = tool_handler
        self.max_rounds = max_rounds

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        conversation = list(messages)
        for _ in range(self.max_rounds):
            message = self.client.complete_message(
                conversation,
                max_tokens=max_tokens,
                temperature=temperature,
                tools=self.tools,
                tool_choice="auto",
            )
            calls = message.get("tool_calls") or []
            if not calls:
                content = message.get("content")
                if not isinstance(content, str):
                    raise ClientError("tool-calling response content is not a string")
                return content
            conversation.append(dict(message))
            for call in calls:
                if not isinstance(call, Mapping):
                    raise ClientError("tool call must be an object")
                result = self.tool_handler(call)
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(call.get("id", "")),
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
        raise ClientError(f"validator exceeded {self.max_rounds} tool rounds")


class RagChatClient:
    """Add actual Wikipedia retrieval evidence to every candidate answer."""

    def __init__(
        self,
        client: ChatClient,
        retriever: HttpRetriever,
        *,
        policy: str = "",
        retrieval_limit: int = 3,
    ):
        self.client = client
        self.config = client.config
        self.retriever = retriever
        self.policy = policy
        self.retrieval_limit = retrieval_limit
        self.last_evidence: list[Any] = []
        self.last_query = ""

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        conversation = list(messages)
        user_indexes = [
            index for index, message in enumerate(conversation)
            if isinstance(message, Mapping) and message.get("role") == "user"
        ]
        if not user_indexes:
            raise ValueError("RAG answering requires a user prompt")
        user_index = user_indexes[-1]
        query = conversation[user_index].get("content", "")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("RAG answering requires a non-empty user prompt")
        self.last_query = query
        self.last_evidence = self.retriever.search(query, limit=self.retrieval_limit)
        if self.policy and not any(
            isinstance(message, Mapping)
            and message.get("role") == "system"
            and message.get("content") == self.policy
            for message in conversation
        ):
            conversation.insert(0, {"role": "system", "content": self.policy})
            user_index += 1
        evidence_message = {
            "role": "system",
            "content": (
                "Wiki RAG evidence for the user's question. Use this retrieved evidence "
                "for every factual claim and do not answer from memory alone.\n"
                + json.dumps(self.last_evidence, ensure_ascii=False, default=str)
            ),
        }
        conversation.insert(user_index, evidence_message)
        return self.client.complete(
            conversation, max_tokens=max_tokens, temperature=temperature
        )
