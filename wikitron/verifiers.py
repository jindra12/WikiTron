"""Pluggable verifiers for correctness, RAG use, and evidence support."""

from __future__ import annotations

import json
import shlex
from typing import Any, Mapping, Sequence

from .clients import ChatClient
from .data import prompt_from_example
from .resources import run_command


def answer_from_example(example: Mapping[str, object]) -> str:
    """Extract the final assistant answer from an example."""

    if isinstance(example.get("answer"), str):
        return example["answer"]
    messages = example.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if isinstance(message, Mapping) and message.get("role") == "assistant":
                content = message.get("content")
                if isinstance(content, str):
                    return content
    raise ValueError("example has no assistant answer")


def parse_verdict(value: str | Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a verifier JSON object and require all three metrics."""

    if isinstance(value, str):
        text = value.strip()
        if text.startswith("```"):
            text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("verifier response must be a JSON object") from exc
    if not isinstance(value, Mapping):
        raise ValueError("verifier response must be a JSON object")
    required = ("correct", "rag_used", "evidence_supported")
    missing = [key for key in required if key not in value]
    if missing:
        raise ValueError(f"verifier response is missing: {missing}")
    for key in required:
        if not isinstance(value[key], bool):
            raise ValueError(f"verifier field {key} must be boolean")
    reason = value.get("reason", "")
    if not isinstance(reason, str):
        raise ValueError("verifier reason must be a string")
    return {**value, "reason": reason}


def build_verification_prompt(
    example: Mapping[str, object],
    evidence: Sequence[Any] = (),
) -> str:
    """Build a compact prompt asking for machine-readable verification."""

    payload = {
        "prompt": prompt_from_example(example),
        "answer": answer_from_example(example),
        "evidence": list(evidence),
    }
    return (
        "Verify the answer against the supplied evidence. Return only JSON with "
        "boolean fields correct, rag_used, evidence_supported and a string reason. "
        "rag_used is true only when the answer used relevant retrieved evidence.\n"
        + json.dumps(payload, ensure_ascii=False)
    )


class ChatVerifier:
    """Use a second chat model as the offline evaluator."""

    def __init__(self, client: ChatClient):
        self.client = client

    def verify(
        self,
        example: Mapping[str, object],
        evidence: Sequence[Any] = (),
    ) -> dict[str, Any]:
        response = self.client.complete(
            [{"role": "user", "content": build_verification_prompt(example, evidence)}]
        )
        return parse_verdict(response)


class CommandVerifier:
    """Use an external command that reads one JSON example on stdin."""

    def __init__(self, command: str | Sequence[str], timeout_seconds: float = 60.0):
        self.command = shlex.split(command) if isinstance(command, str) else list(command)
        self.timeout_seconds = timeout_seconds
        if not self.command:
            raise ValueError("verifier command cannot be empty")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

    def verify(
        self,
        example: Mapping[str, object],
        evidence: Sequence[Any] = (),
    ) -> dict[str, Any]:
        payload = json.dumps({"example": example, "evidence": list(evidence)})
        completed = run_command(
            self.command,
            input_text=payload,
            timeout_seconds=self.timeout_seconds,
        )
        return parse_verdict(completed.stdout)
