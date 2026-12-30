"""Small OpenAI-compatible HTTP clients with no third-party dependencies."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import ClientConfig, RetrieverConfig
from .env import read_env_file


class _DefaultMaxTokens:
    pass


_DEFAULT_MAX_TOKENS = _DefaultMaxTokens()


VALIDATOR_SYSTEM_PROMPT = (
    "You are the WikiTron validator. Verify each answer online from a reputable source, "
    "preferably a source similar to Wikipedia. Do not add unverified test questions or grade "
    "unverified answers. If you do not have access to the internet, shut down the validation "
    "run immediately and report that online verification is unavailable."
)


def validator_messages(content: str) -> list[dict[str, str]]:
    """Wrap a validator request with its online-verification policy."""

    return [
        {"role": "system", "content": VALIDATOR_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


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
        self.last_duration_seconds: float | None = None
        self.last_completion_tokens: int | None = None

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None | _DefaultMaxTokens = _DEFAULT_MAX_TOKENS,
        temperature: float | None = None,
    ) -> str:
        if max_tokens is _DEFAULT_MAX_TOKENS:
            max_tokens = self.config.max_tokens
        payload = {
            "model": self.config.model,
            "messages": list(messages),
            "temperature": self.config.temperature if temperature is None else temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        api_key = ""
        if self.config.api_key_env:
            api_key = os.environ.get(self.config.api_key_env, "")
            if not api_key:
                env_path = Path(__file__).resolve().parent.parent / ".env"
                api_key = read_env_file(env_path).get(self.config.api_key_env, "")
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort
        started = time.perf_counter()
        response = post_json(
            _chat_completions_url(self.config.url),
            payload,
            api_key=api_key,
            timeout_seconds=self.config.timeout_seconds,
        )
        self.last_duration_seconds = time.perf_counter() - started
        usage = response.get("usage") if isinstance(response, Mapping) else None
        completion_tokens = usage.get("completion_tokens") if isinstance(usage, Mapping) else None
        self.last_completion_tokens = (
            int(completion_tokens)
            if isinstance(completion_tokens, (int, float)) and not isinstance(completion_tokens, bool)
            else None
        )
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ClientError("chat response has no choices[0].message.content") from exc
        if not isinstance(content, str):
            raise ClientError("chat response content is not a string")
        return content


def complete_batch(
    client: ChatClient,
    messages: Sequence[Mapping[str, Any]],
    *,
    expected_count: int,
    parse_batch: Callable[[str, int], list[dict[str, str]]],
    max_attempts: int = 5,
) -> list[dict[str, str]]:
    """Request an unbounded batch and retry until it has the exact item count."""

    if expected_count <= 0 or max_attempts <= 0:
        raise ValueError("batch count and retry attempts must be positive")
    last_error: ValueError | None = None
    for attempt in range(max_attempts):
        response = client.complete(messages, max_tokens=None)
        try:
            return parse_batch(response, expected_count)
        except ValueError as exc:
            last_error = exc
            if attempt + 1 < max_attempts:
                messages = [
                    *messages,
                    {"role": "assistant", "content": response},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous response was invalid: {exc} Return only a new JSON "
                            f"object with an 'examples' list containing exactly {expected_count} "
                            "valid examples. Do not return more or fewer examples."
                        ),
                    },
                ]
    raise ValueError(
        f"validator did not return exactly {expected_count} examples after "
        f"{max_attempts} attempts: {last_error}"
    ) from last_error


class Retriever(Protocol):
    def search(self, query: str, *, limit: int = 5) -> list[Any]:
        """Return retrieved evidence for a query."""


class HttpRetriever:
    """Retrieve evidence from a configurable vector-RAG HTTP endpoint."""

    def __init__(self, config: RetrieverConfig):
        self.config = config
        self.last_duration_seconds: float | None = None

    def search(self, query: str, *, limit: int = 5) -> list[Any]:
        if not query.strip() or limit <= 0:
            raise ValueError("query and limit must be positive")
        started = time.perf_counter()
        response = post_json(
            self.config.url,
            {"query": query, "limit": limit},
            timeout_seconds=self.config.timeout_seconds,
        )
        self.last_duration_seconds = time.perf_counter() - started
        results = response.get("results") if isinstance(response, Mapping) else response
        if not isinstance(results, list):
            raise ClientError("retriever response must be a list or contain results")
        return results


class RagChatClient:
    """Add actual Wikipedia retrieval evidence to every candidate answer."""

    def __init__(
        self,
        client: ChatClient,
        retriever: Retriever | None,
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
        self.last_retrieval_duration_seconds: float | None = None

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None | _DefaultMaxTokens = _DEFAULT_MAX_TOKENS,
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
        if self.retriever is not None:
            retrieval_started = time.perf_counter()
            self.last_evidence = self.retriever.search(query, limit=self.retrieval_limit)
            self.last_retrieval_duration_seconds = time.perf_counter() - retrieval_started
        else:
            self.last_evidence = []
            self.last_retrieval_duration_seconds = None
        if self.policy and not any(
            isinstance(message, Mapping)
            and message.get("role") == "system"
            and message.get("content") == self.policy
            for message in conversation
        ):
            conversation.insert(0, {"role": "system", "content": self.policy})
            user_index += 1
        if self.retriever is not None:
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
