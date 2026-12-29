"""Small OpenAI-compatible HTTP clients with no third-party dependencies."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import ClientConfig, RetrieverConfig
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

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        payload = {
            "model": self.config.model,
            "messages": list(messages),
            "max_tokens": max_tokens or self.config.max_tokens,
            "temperature": self.config.temperature if temperature is None else temperature,
        }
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
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ClientError("chat response has no choices[0].message.content") from exc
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
