"""Pre-publish AA benchmarks and Python-generated comparison graphs."""

from __future__ import annotations

import csv
import html
import io
import json
import math
import re
import shlex
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.request import Request, urlopen

from .clients import ChatClient, validator_messages
from .pipeline import extract_json_object
from .resources import run_command

AA_OMNISCIENCE_DATASET_URL = (
    "https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1/"
    "resolve/main/AA-Omniscience_dataset_public.csv"
)
AA_OMNISCIENCE_API_URL = "https://artificialanalysis.ai/api/evaluations/omniscience/models"
OUTCOMES = {"correct", "incorrect", "partial", "abstained"}
AA_ANSWERER_SYSTEM_PROMPT = (
    "You are answering an AA-Omniscience knowledge benchmark without tools or external context. "
    "Answer only when you are confident. It is better to abstain than to give an incorrect answer. "
    "If you do not know the answer, say that you are not certain. Return only the answer."
)


def _root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else _root() / path


class BenchmarkError(RuntimeError):
    """A benchmark input, command, or result could not be processed."""


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def load_aa_omniscience_questions(
    source: str | Path = AA_OMNISCIENCE_DATASET_URL, limit: int | None = None
) -> list[dict[str, str]]:
    """Load the public AA-Omniscience CSV from a local path or HTTPS URL."""

    if limit is not None and limit <= 0:
        raise ValueError("benchmark question limit must be positive")
    path = _resolve(source)
    if path.is_file():
        text = path.read_text(encoding="utf-8-sig")
    else:
        request = Request(str(source), headers={"User-Agent": "WikiTron-Benchmarks/1.0"})
        try:
            with urlopen(request, timeout=120) as response:
                text = response.read().decode("utf-8-sig")
        except OSError as exc:
            raise BenchmarkError(f"could not download AA-Omniscience questions: {exc}") from exc
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or not {"question", "answer"}.issubset(reader.fieldnames):
        raise BenchmarkError("AA-Omniscience CSV needs question and answer columns")
    questions = []
    for row in reader:
        question = (row.get("question") or "").strip()
        answer = (row.get("answer") or "").strip()
        if not question or not answer:
            raise BenchmarkError("AA-Omniscience contains an empty question or answer")
        questions.append({
            "question": question,
            "answer": answer,
            "question_id": row.get("question_id") or str(len(questions) + 1),
            "domain": row.get("domain") or "",
            "subtopic": row.get("subtopic") or "",
        })
        if limit is not None and len(questions) >= limit:
            break
    if not questions:
        raise BenchmarkError("AA-Omniscience dataset contains no questions")
    return questions


def _topic_key(domain: str, subtopic: str) -> tuple[str, str]:
    return domain.strip().casefold(), subtopic.strip().casefold()


def _benchmark_catalog(questions: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    catalog: dict[tuple[str, str], dict[str, str]] = {}
    for item in questions:
        domain = str(item.get("domain", "")).strip()
        subtopic = str(item.get("subtopic", "")).strip()
        if domain and subtopic:
            catalog.setdefault(_topic_key(domain, subtopic), {
                "domain": domain, "subtopic": subtopic,
            })
    return [catalog[key] for key in sorted(catalog)]


def build_benchmark_selection_prompt(
    categories: Sequence[str], catalog: Sequence[Mapping[str, str]]
) -> str:
    """Ask the validator to find the closest public benchmark topics."""

    if not categories:
        raise ValueError("benchmark categories cannot be empty")
    return (
        "You are the WikiTron benchmark selector. Research the supplied public "
        "AA-Omniscience catalog and select the benchmark topics closest to the "
        "Wikipedia categories around which the LoRA was trained. Prioritize one "
        "topic for each category, then add closely related topics. Select between "
        "1 and 8 topics. Return only a JSON object with a 'topics' list. Each item "
        "must contain exact 'domain' and 'subtopic' strings copied from the catalog; "
        "do not invent topics or include questions.\n"
        + json.dumps({"categories": list(categories), "catalog": list(catalog)}, ensure_ascii=False)
    )


def parse_benchmark_selection(
    text: str, catalog: Sequence[Mapping[str, str]], max_topics: int = 8
) -> list[dict[str, str]]:
    """Validate validator-selected topics against the actual benchmark catalog."""

    if max_topics <= 0:
        raise ValueError("benchmark topic limit must be positive")
    value = extract_json_object(text)
    raw_topics = value.get("topics")
    if not isinstance(raw_topics, list) or not raw_topics:
        raise BenchmarkError("benchmark selector must return a non-empty 'topics' list")
    if len(raw_topics) > max_topics:
        raise BenchmarkError(f"benchmark selector returned more than {max_topics} topics")
    available = {
        _topic_key(str(item["domain"]), str(item["subtopic"])): {
            "domain": str(item["domain"]), "subtopic": str(item["subtopic"]),
        }
        for item in catalog
    }
    selected: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw_topics:
        if not isinstance(item, Mapping):
            raise BenchmarkError("each selected benchmark topic must be an object")
        domain = item.get("domain")
        subtopic = item.get("subtopic")
        if not isinstance(domain, str) or not isinstance(subtopic, str):
            raise BenchmarkError("selected benchmark topics need string domain and subtopic fields")
        key = _topic_key(domain, subtopic)
        if key not in available:
            raise BenchmarkError(f"selected benchmark topic is not in the catalog: {domain} / {subtopic}")
        if key not in seen:
            selected.append(available[key])
            seen.add(key)
    return selected


def select_aa_benchmark_questions(
    questions: Sequence[Mapping[str, str]],
    categories: Sequence[str],
    validator_client: ChatClient,
    *,
    source: str = AA_OMNISCIENCE_DATASET_URL,
    max_topics: int = 8,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Select AA questions whose domains/subtopics match the training categories."""

    if not categories:
        raise ValueError("benchmark categories cannot be empty")
    catalog = _benchmark_catalog(questions)
    if not catalog:
        raise BenchmarkError("AA-Omniscience dataset has no domain/subtopic catalog")
    response = validator_client.complete(
        validator_messages(build_benchmark_selection_prompt(categories, catalog)),
        max_tokens=None,
        temperature=0.0,
    )
    selected = parse_benchmark_selection(response, catalog, max_topics=max_topics)
    selected_keys = {_topic_key(item["domain"], item["subtopic"]) for item in selected}
    filtered = [
        dict(item) for item in questions
        if _topic_key(str(item.get("domain", "")), str(item.get("subtopic", ""))) in selected_keys
    ]
    if not filtered:
        raise BenchmarkError("selected benchmark topics contain no AA-Omniscience questions")
    selection = {
        "selection": "validator-category-match",
        "categories": list(categories),
        "topics": selected,
        "source": source,
    }
    return filtered, selection


def parse_aa_verdict(text: str) -> dict[str, Any]:
    """Parse the validator's AA outcome and supporting evidence."""

    value = extract_json_object(text)
    outcome = value.get("outcome")
    if outcome not in OUTCOMES:
        raise BenchmarkError(f"AA validator outcome must be one of {sorted(OUTCOMES)}")
    rating = _number(value.get("rating"))
    if rating is None or not 0 <= rating <= 100:
        raise BenchmarkError("AA validator rating must be a number from 0 to 100")
    reason = value.get("reason", "")
    sources = value.get("sources", [])
    if not isinstance(reason, str) or not isinstance(sources, list) or any(
        not isinstance(source, str) for source in sources
    ):
        raise BenchmarkError("AA validator reason and sources have invalid types")
    return {"outcome": outcome, "rating": rating, "reason": reason, "sources": sources}


def grade_aa_answer(
    validator_client: ChatClient, question: Mapping[str, str], answer: str
) -> dict[str, Any]:
    """Grade one AA answer through the configured OpenAI-compatible validator."""

    prompt = (
        "You are validating an AA-Omniscience answer. Verify the model answer against "
        "the reference and reputable online sources. Classify the answer as exactly one "
        "of correct (fully equivalent), incorrect (contradicts the reference), partial "
        "(accurate but incomplete), or abstained (no answer attempted). Return only a "
        "JSON object with string 'outcome', numeric 'rating' from 0 to 100, string "
        "'reason', and a 'sources' list of strings.\n"
        + json.dumps({"question": question["question"], "reference_answer": question["answer"], "model_answer": answer}, ensure_ascii=False)
    )
    response = validator_client.complete(
        validator_messages(prompt), max_tokens=None, temperature=0.0
    )
    return parse_aa_verdict(response)


def fetch_aa_omniscience_leaderboard(limit: int = 10) -> list[dict[str, Any]]:
    """Read the public Artificial Analysis Omniscience leaderboard feed."""

    if limit < 0:
        raise ValueError("leaderboard limit cannot be negative")
    request = Request(AA_OMNISCIENCE_API_URL, headers={"User-Agent": "WikiTron-Benchmarks/1.0"})
    try:
        with urlopen(request, timeout=60) as response:
            payload = json.loads(response.read())
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"could not read AA-Omniscience leaderboard: {exc}") from exc
    rows = payload if isinstance(payload, list) else payload.get("models", []) if isinstance(payload, Mapping) else []
    comparisons = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        score = _number(row.get("score", row.get("omniscience")))
        name = row.get("shortName") or row.get("name") or row.get("slug")
        if score is None or not -100 <= score <= 100 or not isinstance(name, str) or not name.strip():
            continue
        comparisons.append({"model_name": name.strip(), "score": score, "source": "Artificial Analysis"})
    if not comparisons and limit:
        raise BenchmarkError("AA-Omniscience leaderboard contains no scored models")
    comparisons.sort(key=lambda item: item["score"], reverse=True)
    return comparisons[:limit]


def run_aa_omniscience(
    client: ChatClient,
    validator_client: ChatClient,
    questions: Sequence[Mapping[str, str]],
    *,
    model_name: str,
    input_model: str,
    leaderboard: Sequence[Mapping[str, Any]] | None = None,
    comparison_count: int = 10,
) -> dict[str, Any]:
    """Run the public AA subset and calculate AA-style recall/hallucination metrics."""

    if not model_name.strip() or not input_model.strip():
        raise ValueError("benchmark model name and input model are required")
    if not questions:
        raise ValueError("at least one AA-Omniscience question is required")
    if comparison_count < 0:
        raise ValueError("comparison count cannot be negative")
    examples = []
    counts = {outcome: 0 for outcome in OUTCOMES}
    for item in questions:
        answer = client.complete(
            [
                {"role": "system", "content": AA_ANSWERER_SYSTEM_PROMPT},
                {"role": "user", "content": item["question"]},
            ],
            max_tokens=None,
            temperature=0.0,
        )
        if not answer.strip():
            raise BenchmarkError("benchmark model returned an empty answer")
        verdict = grade_aa_answer(validator_client, item, answer)
        counts[verdict["outcome"]] += 1
        examples.append({
            "question_id": item.get("question_id", ""),
            "question": item["question"],
            "reference_answer": item["answer"],
            "model_answer": answer,
            **verdict,
        })
    total = len(examples)
    correct = counts["correct"]
    incorrect = counts["incorrect"]
    non_correct = total - correct
    score = (correct - incorrect) / total * 100
    result = {
        "benchmark": "aa-omniscience",
        "model_name": model_name,
        "input_model": input_model,
        "score": score,
        "metrics": {
            "accuracy_percent": correct / total * 100,
            "hallucination_rate_percent": incorrect / non_correct * 100 if non_correct else 0.0,
            "correct": correct,
            "incorrect": incorrect,
            "partial": counts["partial"],
            "abstained": counts["abstained"],
            "questions": total,
        },
        "examples": examples,
    }
    if comparison_count == 0:
        comparisons = []
    else:
        comparisons = [dict(row) for row in (
            leaderboard if leaderboard is not None else fetch_aa_omniscience_leaderboard(comparison_count)
        )][:comparison_count]
    comparisons.append({"model_name": model_name, "score": score, "is_trained_model": True})
    result["comparisons"] = comparisons
    return result


def run_external_benchmark(
    command: str,
    *,
    model_name: str,
    input_model: str,
    output_dir: str | Path,
    benchmark_name: str = "aa",
    timeout_seconds: float = 3600,
) -> dict[str, Any]:
    """Run an AA harness command and normalize its JSON score output."""

    if not model_name.strip() or not input_model.strip():
        raise ValueError("benchmark model name and input model are required")
    output_dir = _resolve(output_dir)
    arguments = [
        token.replace("{model_name}", model_name)
        .replace("{input_model}", input_model)
        .replace("{output_dir}", str(output_dir))
        for token in shlex.split(command)
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    completed = run_command(arguments, timeout_seconds=timeout_seconds, cwd=str(output_dir))
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise BenchmarkError("AA harness must print one JSON object to stdout") from exc
    if not isinstance(payload, Mapping):
        raise BenchmarkError("AA harness JSON must be an object")
    score = _number(payload.get("score"))
    if score is None:
        raise BenchmarkError("AA harness JSON needs a numeric 'score'")
    comparisons = payload.get("comparisons", [])
    if not isinstance(comparisons, list):
        raise BenchmarkError("AA harness comparisons must be a list")
    comparisons = [dict(row) for row in comparisons if isinstance(row, Mapping)]
    comparisons.append({"model_name": model_name, "score": score, "is_trained_model": True})
    return {
        "benchmark": benchmark_name,
        "model_name": model_name,
        "input_model": input_model,
        "score": score,
        "metrics": payload.get("metrics", {}),
        "comparisons": comparisons,
        "harness": payload,
    }


def write_comparison_graph(result: Mapping[str, Any], output_path: str | Path) -> Path:
    """Write a dependency-free SVG bar chart comparing model scores."""

    comparisons = [row for row in result.get("comparisons", []) if isinstance(row, Mapping)]
    if not comparisons:
        comparisons = [{"model_name": result["model_name"], "score": result["score"]}]
    rows = []
    for row in comparisons:
        score = _number(row.get("score"))
        name = row.get("model_name")
        if score is not None and isinstance(name, str) and name.strip():
            rows.append((name.strip(), score, bool(row.get("is_trained_model"))))
    if not rows:
        raise BenchmarkError("comparison graph has no numeric model scores")
    rows.sort(key=lambda row: row[1])
    width, label_width, plot_width = 1200, 360, 760
    row_height, top, bottom = 34, 82, 54
    height = top + len(rows) * row_height + bottom
    low = min(0.0, min(row[1] for row in rows))
    high = max(0.0, max(row[1] for row in rows))
    if low == high:
        low, high = low - 1, high + 1
    left = label_width
    def x(value: float) -> float:
        return left + (value - low) / (high - low) * plot_width
    zero = x(0)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="24" y="34" font-family="sans-serif" font-size="22" font-weight="bold">{html.escape(str(result["benchmark"]))}: {html.escape(str(result["model_name"]))}</text>',
        f'<text x="24" y="58" font-family="sans-serif" font-size="13" fill="#475569">Higher scores are better; the trained model is blue.</text>',
        f'<line x1="{zero:.2f}" y1="{top - 12}" x2="{zero:.2f}" y2="{height - bottom + 8}" stroke="#64748b" stroke-width="1"/>',
    ]
    for index, (name, score, trained) in enumerate(rows):
        y = top + index * row_height
        end = x(score)
        color = "#2563eb" if trained else "#94a3b8"
        parts.extend([
            f'<text x="24" y="{y + 20}" font-family="sans-serif" font-size="14">{html.escape(name)}</text>',
            f'<rect x="{min(zero, end):.2f}" y="{y + 5}" width="{max(1, abs(end - zero)):.2f}" height="20" rx="3" fill="{color}"/>',
            f'<text x="{min(width - 90, max(24, end + 8)):.2f}" y="{y + 20}" font-family="sans-serif" font-size="13">{score:.2f}</text>',
        ])
    parts.append('</svg>')
    output = _resolve(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return output


def write_benchmark_outputs(results: Sequence[Mapping[str, Any]], output_dir: str | Path) -> dict[str, Any]:
    """Write machine-readable results and one SVG graph per benchmark."""

    output = _resolve(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / "benchmark-results.json"
    results_path.write_text(json.dumps(list(results), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    graphs = []
    used_names = set()
    for index, result in enumerate(results):
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(result["benchmark"])).strip("-") or f"benchmark-{index}"
        if name in used_names:
            name = f"{name}-{index}"
        used_names.add(name)
        graphs.append(str(write_comparison_graph(result, output / f"{name}.svg")))
    return {"results_path": str(results_path), "graphs": graphs}


def run_prepublish(
    *,
    client: ChatClient,
    validator_client: ChatClient,
    model_name: str,
    input_model: str,
    output_dir: str | Path,
    benchmarks: Sequence[str] = ("aa-omniscience",),
    aa_commands: Sequence[str] = (),
    dataset: str | Path = AA_OMNISCIENCE_DATASET_URL,
    limit: int | None = None,
    comparison_count: int = 10,
    timeout_seconds: float = 3600,
    leaderboard: Sequence[Mapping[str, Any]] | None = None,
    categories: Sequence[str] = (),
) -> dict[str, Any]:
    """Run selected benchmarks and write their pre-publish artifacts."""

    if not benchmarks:
        raise ValueError("select at least one benchmark")
    if limit is not None and limit <= 0:
        raise ValueError("benchmark question limit must be positive")
    categories = tuple(categories)
    output = _resolve(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for benchmark in benchmarks:
        if benchmark == "aa-omniscience":
            questions = load_aa_omniscience_questions(dataset, None if categories else limit)
            selection = None
            if categories:
                questions, selection = select_aa_benchmark_questions(
                    questions, categories, validator_client, source=str(dataset)
                )
                if limit is not None:
                    questions = questions[:limit]
            result = run_aa_omniscience(
                client, validator_client, questions, model_name=model_name,
                input_model=input_model, leaderboard=leaderboard,
                comparison_count=comparison_count,
            )
            if selection is not None:
                result["benchmark_selection"] = selection
            results.append(result)
        elif benchmark == "aa":
            if not aa_commands:
                raise BenchmarkError("the aa benchmark requires at least one --aa-command")
            for command in aa_commands:
                result = run_external_benchmark(
                    command, model_name=model_name, input_model=input_model,
                    output_dir=output, benchmark_name="aa", timeout_seconds=timeout_seconds,
                )
                if categories:
                    result["benchmark_selection"] = {
                        "selection": "explicit-harness",
                        "categories": list(categories),
                    }
                results.append(result)
        else:
            raise ValueError(f"unknown benchmark: {benchmark}")
    artifacts = write_benchmark_outputs(results, output)
    return {
        "model_name": model_name,
        "input_model": input_model,
        "categories": list(categories),
        "results": results,
        **artifacts,
    }
