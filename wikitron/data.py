"""JSONL dataset helpers shared by generation, training, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def validate_example(example: Mapping[str, object]) -> None:
    """Check the small schema accepted by llama-tq and the evaluator."""

    if not isinstance(example, Mapping):
        raise ValueError("each example must be a JSON object")
    if "messages" not in example and "text" not in example:
        raise ValueError("example needs messages or text")
    messages = example.get("messages")
    if messages is None:
        return
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for message in messages:
        if not isinstance(message, Mapping) or "role" not in message:
            raise ValueError("each message needs a role")
        if "content" not in message and "tool_calls" not in message:
            raise ValueError("each message needs content or tool_calls")


def chat_example(
    prompt: str,
    answer: str,
    *,
    category: str = "",
    source: str = "",
    policy: str = "",
) -> dict[str, object]:
    """Build a chat example while retaining metadata for evaluation."""

    if not prompt.strip() or not answer.strip():
        raise ValueError("prompt and answer cannot be empty")
    messages: list[dict[str, str]] = []
    if policy:
        messages.append({"role": "system", "content": policy})
    messages.extend(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    )
    example: dict[str, object] = {"messages": messages}
    if category:
        example["category"] = category
    if source:
        example["source"] = source
    return example


def read_jsonl(path: str | Path) -> list[dict[str, object]]:
    """Read and validate non-blank JSONL lines with useful line errors."""

    examples: list[dict[str, object]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
                validate_example(example)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"invalid JSONL at line {line_number}: {exc}") from exc
            examples.append(example)
    return examples


def write_jsonl(path: str | Path, examples: Iterable[Mapping[str, object]]) -> None:
    """Write examples as UTF-8 JSONL, creating the parent directory."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for example in examples:
            validate_example(example)
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def split_examples(
    examples: Sequence[Mapping[str, object]],
    *,
    base_size: int,
    training_size: int,
    validation_size: int,
) -> dict[str, list[Mapping[str, object]]]:
    """Split a sequence into disjoint regression, training, and validation sets."""

    if min(base_size, training_size, validation_size) < 0:
        raise ValueError("split sizes cannot be negative")
    required = base_size + training_size + validation_size
    if required > len(examples):
        raise ValueError(f"need {required} examples, received {len(examples)}")
    base_end = base_size
    training_end = base_end + training_size
    validation_end = training_end + validation_size
    return {
        "regression": list(examples[:base_end]),
        "training": list(examples[base_end:training_end]),
        "final_validation": list(examples[training_end:validation_end]),
    }


def prompt_from_example(example: Mapping[str, object]) -> str:
    """Extract the last user prompt from a chat or plain-text example."""

    if "text" in example:
        text = example["text"]
        if not isinstance(text, str):
            raise ValueError("text example must contain a string")
        return text
    messages = example.get("messages")
    if not isinstance(messages, list):
        raise ValueError("example has no messages")
    for message in reversed(messages):
        if isinstance(message, Mapping) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
    raise ValueError("example has no user prompt")
