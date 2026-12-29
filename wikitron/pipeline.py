"""Dataset generation and offline evaluation orchestration."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from .clients import ChatClient, HttpRetriever
from .config import DatasetConfig
from .data import chat_example, prompt_from_example
from .verifiers import ChatVerifier


AGENTS_POLICY = """You are a careful research assistant. Doubt everything you know. Always look up every fact in the WikiTron Wikipedia vector RAG, even for extremely basic facts. Do not answer from memory alone. Use relevant retrieved evidence for every factual claim, cite the sources, and give a concise claim, query, evidence, verdict trace. Do not invent evidence."""


def build_generation_prompt(topic: str, index: int, *, adaptive: bool = False) -> str:
    """Ask for one unique prompt/answer pair in the requested topic."""

    if not topic.strip() or index < 0:
        raise ValueError("topic and a non-negative index are required")
    adaptive_text = (
        " Prefer topics where the evaluator reported weak performance."
        if adaptive
        else ""
    )
    return (
        f"Create example {index} about {topic}.{adaptive_text} "
        "Return only a JSON object with non-empty string fields prompt and answer. "
        "The answer must be self-contained and factually careful."
    )


def extract_json_object(text: str) -> Mapping[str, Any]:
    """Extract a JSON object from a plain or fenced model response."""

    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start < 0 or end < start:
            raise ValueError("model response does not contain a JSON object")
        try:
            value = json.loads(stripped[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("model response contains invalid JSON") from exc
    if not isinstance(value, Mapping):
        raise ValueError("model response must be a JSON object")
    return value


def parse_generated_example(text: str) -> dict[str, str]:
    """Validate the prompt/answer JSON requested from the trainee model."""

    value = extract_json_object(text)
    prompt, answer = value.get("prompt"), value.get("answer")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("generated prompt must be a non-empty string")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("generated answer must be a non-empty string")
    return {"prompt": prompt, "answer": answer}


def generate_dataset(
    client: ChatClient,
    config: DatasetConfig,
    count: int,
    *,
    source: str,
    policy: str = "",
    adaptive: bool = False,
    offset: int = 0,
) -> list[dict[str, object]]:
    """Generate a dataset sequentially to avoid overloading the model backend."""

    if count < 0 or offset < 0:
        raise ValueError("count and offset cannot be negative")
    config.validate()
    examples: list[dict[str, object]] = []
    for index in range(count):
        topic = config.topics[index % len(config.topics)]
        prompt = build_generation_prompt(topic, offset + index, adaptive=adaptive)
        messages = []
        if policy:
            messages.append({"role": "system", "content": policy})
        messages.append({"role": "user", "content": prompt})
        generated = parse_generated_example(client.complete(messages))
        examples.append(
            chat_example(
                generated["prompt"],
                generated["answer"],
                category=topic,
                source=source,
                policy=policy,
            )
        )
    return examples


def ensure_disjoint(datasets: Mapping[str, Sequence[Mapping[str, object]]]) -> None:
    """Reject duplicate prompts across regression, training, and validation sets."""

    seen: dict[str, str] = {}
    for source, examples in datasets.items():
        for example in examples:
            prompt = prompt_from_example(example)
            if prompt in seen:
                raise ValueError(f"duplicate prompt across {seen[prompt]} and {source}")
            seen[prompt] = source


def generate_datasets(
    client: ChatClient,
    config: DatasetConfig,
) -> dict[str, list[dict[str, object]]]:
    """Generate all three roles with separate offsets and a held-out final set."""

    config.validate()
    base_size = config.base_prompt_set_size
    training_size = config.training_set_size
    datasets = {
        "regression": generate_dataset(
            client, config, base_size, source="regression", offset=0
        ),
        "training": generate_dataset(
            client,
            config,
            training_size,
            source="training",
            policy=AGENTS_POLICY,
            adaptive=config.adaptive,
            offset=base_size,
        ),
        "final_validation": generate_dataset(
            client,
            config,
            config.final_validation_set_size,
            source="final_validation",
            policy=AGENTS_POLICY,
            offset=base_size + training_size,
        ),
    }
    ensure_disjoint(datasets)
    return datasets


def evaluate_dataset(
    verifier: ChatVerifier,
    examples: Sequence[Mapping[str, object]],
    retriever: HttpRetriever | None = None,
) -> list[dict[str, Any]]:
    """Evaluate examples sequentially, optionally retrieving evidence for each."""

    results: list[dict[str, Any]] = []
    for example in examples:
        prompt = prompt_from_example(example)
        evidence = retriever.search(prompt, limit=3) if retriever else []
        verdict = verifier.verify(example, evidence)
        results.append(
            {
                **verdict,
                "prompt": prompt,
                "category": example.get("category", ""),
            }
        )
    return results
