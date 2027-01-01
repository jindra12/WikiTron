"""Build and publish a Hugging Face package for a fully passed WikiTron run."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .clients import VALIDATOR_SYSTEM_PROMPT
from .config import RagConfig
from .data import chat_example, write_jsonl
from .main_training import training_example
from .rag_categories import parse_run_categories
from .speed import collect_speed

REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
LICENSE_PATTERN = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
GRAPHRAG_REVISION = "5faaaf4f5685fa2056fa8c3bf9342cb089f2942f"
LLAMA_TQ_REVISION = "3d8afce8678c296dfed7d10664517a6739a790f6"


def _root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else _root() / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _json_value(value: Any) -> Any:
    if not value:
        return []
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return value


def validate_repo_id(repo_id: str) -> None:
    if not REPO_ID_PATTERN.fullmatch(repo_id) or ".." in repo_id:
        raise ValueError("Hugging Face repo ID must use the namespace/name convention")


def _load_passed_run(
    database: Path, run_id: int | None
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    try:
        if run_id is None:
            run_row = connection.execute(
                "SELECT * FROM main_training_runs "
                "WHERE status = 'completed' AND passed = 1 AND regression_passed = 1 "
                "ORDER BY id DESC LIMIT 1"
            ).fetchone()
        else:
            run_row = connection.execute(
                "SELECT * FROM main_training_runs WHERE id = ?", (run_id,)
            ).fetchone()
        if run_row is None:
            raise ValueError("no matching main-training run was found")
        run = dict(run_row)
        if run["status"] != "completed" or not run["passed"] or not run["regression_passed"]:
            raise ValueError("the selected run did not pass both improvement and regression gates")
        results = [dict(row) for row in connection.execute(
            "SELECT * FROM main_training_results WHERE run_id = ? ORDER BY prompt_index",
            (run["id"],),
        )]
        expected = run["question_count"]
        if [row["prompt_index"] for row in results] != list(range(expected)):
            raise ValueError("the selected run has incomplete main-training results")
        if any(row["candidate_answer"] is None for row in results):
            raise ValueError("the selected run has incomplete candidate answers")
        regression_id = run["regression_run_id"]
        if regression_id is None:
            raise ValueError("the selected run has no capability regression run")
        regression_row = connection.execute(
            "SELECT * FROM capability_runs WHERE id = ?", (regression_id,)
        ).fetchone()
        if (
            regression_row is None
            or regression_row["status"] != "completed"
            or not regression_row["passed"]
        ):
            raise ValueError("the selected run's capability regression did not pass")
        regression = dict(regression_row)
        regression_results = [dict(row) for row in connection.execute(
            "SELECT * FROM capability_results WHERE run_id = ? ORDER BY prompt_index",
            (regression_id,),
        )]
        expected_regression = regression["total"]
        if [row["prompt_index"] for row in regression_results] != list(range(expected_regression)):
            raise ValueError("the selected run has incomplete capability regression results")
        if any(row["candidate_answer"] is None for row in regression_results):
            raise ValueError("the selected run has incomplete regression candidate answers")
        return run, results, regression, regression_results
    finally:
        connection.close()


def _rag_manifest(
    config: RagConfig, workspace: Path | None, rag_file: Path | None
) -> tuple[dict[str, Any], Path | None, Path | None]:
    source: dict[str, Any] = {}
    conversion: dict[str, Any] = {}
    if workspace is not None:
        source_path = workspace / "source.json"
        conversion_path = workspace / "conversion.json"
        if source_path.exists():
            source = json.loads(source_path.read_text(encoding="utf-8"))
        if conversion_path.exists():
            conversion = json.loads(conversion_path.read_text(encoding="utf-8"))
    if rag_file is None and (workspace is None or not source.get("urls")):
        raise ValueError("provide --rag-file or a RAG workspace with source.json")
    included = None
    if rag_file is not None:
        if not rag_file.is_file():
            raise ValueError(f"RAG file not found: {rag_file}")
        if not (rag_file.name.endswith(".jsonl") or rag_file.name.endswith(".bz2")):
            raise ValueError("included RAG file must be .jsonl or .xml.bz2")
        included = f"input/{rag_file.name}"
    manifest = {
        "config": {
            "size": config.size,
            "articles": conversion.get("articles", config.articles),
            "rag_time_budget_hours": config.rag_time_budget_hours,
            "category": config.category,
            "category_count": config.category_count,
            "categories": conversion.get("categories", []),
            "dump_url": config.dump_url or source.get("dump_url", ""),
            "model": config.model,
            "embedding_model": config.embedding_model,
            "method": config.method,
            "concurrent_requests": config.concurrent_requests,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "chunk_encoding_model": config.chunk_encoding_model,
            "embedding_batch_size": config.embedding_batch_size,
            "max_gleanings": config.max_gleanings,
            "api_base": config.api_base,
            "unobtrusive": config.unobtrusive,
            "unobtrusive_router_url": config.unobtrusive_router_url,
            "unobtrusive_yield_seconds": config.unobtrusive_yield_seconds,
            "unobtrusive_poll_seconds": config.unobtrusive_poll_seconds,
        },
        "sources": {
            "urls": source.get("urls", []),
            "signature": conversion.get("signature", []),
        },
        "corpus_plan": conversion.get("corpus_plan"),
        "included_file": included,
    }
    return manifest, workspace, rag_file


def _training_categories(run: Mapping[str, Any]) -> list[str]:
    return list(parse_run_categories(run.get("categories")))


def _category_payload(
    training_categories: Sequence[str], rag_categories: Sequence[str]
) -> dict[str, Any]:
    return {
        "description": (
            "Wikipedia categories used to select LoRA training questions and guide "
            "the final benchmark topic selection."
        ),
        "training_categories": list(training_categories),
        "rag_categories": list(rag_categories),
    }


def _stage_rag_dataset(
    *,
    output_root: Path,
    repo_id: str,
    workspace: Path | None,
    included: Path | None,
    rag_manifest: Mapping[str, Any],
    training_categories: Sequence[str],
) -> Path:
    """Stage a safe, rebuildable Wikipedia RAG dataset for Hugging Face."""

    package_dir = output_root / "rag-datasets" / repo_id.split("/", 1)[1]
    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True)
    rag_categories = list(rag_manifest.get("config", {}).get("categories", []))
    payload = _category_payload(training_categories, rag_categories)
    _write_json(package_dir / "categories.json", payload)
    for name in ("install.py", "graphrag_compat.py", "item_checkpoints.py", "progress.py"):
        source = Path(__file__).with_name(name if name != "install.py" else "rag_installer.py")
        if source.is_file():
            shutil.copy2(source, package_dir / name)
    (package_dir / "install.py").chmod(0o755)
    (package_dir / "requirements.txt").write_text(
        "graphrag @ git+https://github.com/microsoft/graphrag.git@" + GRAPHRAG_REVISION
        + "#subdirectory=packages/graphrag\n", encoding="utf-8",
    )

    input_dir = package_dir / "input"
    input_dir.mkdir()
    input_source = included
    if input_source is None and workspace is not None:
        candidate = workspace / "input" / "wikipedia.jsonl"
        if candidate.is_file():
            input_source = candidate
    if input_source is not None:
        shutil.copy2(input_source, input_dir / input_source.name)
    dataset_manifest = dict(rag_manifest)
    if input_source is not None and not dataset_manifest.get("included_file"):
        dataset_manifest["included_file"] = f"input/{input_source.name}"
    _write_json(package_dir / "manifest.json", dataset_manifest)

    if workspace is not None:
        for name in ("source.json", "conversion.json", "index.json"):
            source = workspace / name
            if source.is_file():
                shutil.copy2(source, package_dir / name)
        settings = workspace / "settings.yaml"
        if settings.is_file():
            text = re.sub(
                r"(?m)^(\s*api_key:\s*).*$", r"\1${GRAPHRAG_API_KEY}",
                settings.read_text(encoding="utf-8"),
            )
            (package_dir / "settings.yaml").write_text(text, encoding="utf-8")

    category_text = ", ".join(rag_categories) if rag_categories else "all articles (no category filter)"
    training_text = ", ".join(training_categories) if training_categories else "not recorded"
    (package_dir / "README.md").write_text(
        "# WikiTron Wikipedia RAG\n\n"
        f"Hugging Face dataset: `{repo_id}`.\n\n"
        "This dataset contains the exact Wikipedia RAG source metadata, settings, and "
        "available input needed to rebuild the corpus with the pinned GraphRAG installer. "
        "Credentials and model weights are not included.\n\n"
        "## Categories\n\n"
        f"- RAG corpus categories: {category_text}\n"
        f"- LoRA training categories: {training_text}\n\n"
        "The same category lists are recorded in `categories.json` and `manifest.json`. "
        "Category filtering uses direct Wikipedia category links; it does not recursively "
        "expand subcategories.\n\n"
        "## Rebuild\n\n"
        "```bash\n"
        "python -m pip install -r requirements.txt\n"
        "python install.py\n"
        "```\n\n"
        "GraphRAG indexing requires `GRAPHRAG_API_KEY` or the configured `api_base`.\n",
        encoding="utf-8",
    )
    return package_dir


def _export_data(
    package_dir: Path,
    results: list[dict[str, Any]],
    regression_results: list[dict[str, Any]],
    policy: str,
) -> None:
    training, testing, regression = [], [], []
    for row in results:
        training.append(training_example({
            "prompt": row["prompt"],
            "baseline_answer": row["baseline_answer"],
            "candidate_answer": row["candidate_answer"],
            "category": row["category"],
        }, policy))
        example = chat_example(
            row["prompt"], row["candidate_answer"], category=row["category"],
            source="main_training_test", policy=policy,
        )
        example.update({
            "reference_answer": row["reference_answer"],
            "baseline_answer": row["baseline_answer"],
            "baseline_rating": row["baseline_rating"],
            "baseline_correct": bool(row["baseline_correct"]),
            "baseline_reason": row["baseline_reason"],
            "baseline_sources": _json_value(row["baseline_evidence_json"]),
            "candidate_rating": row["candidate_rating"],
            "candidate_correct": bool(row["candidate_correct"]),
            "candidate_reason": row["candidate_reason"],
            "candidate_evidence": _json_value(row["candidate_evidence_json"]),
        })
        testing.append(example)
    for row in regression_results:
        example = chat_example(
            row["prompt"], row["candidate_answer"], category=row["ability"],
            source="capability_regression", policy=policy,
        )
        example.update({
            "reference_answer": row["reference_answer"],
            "baseline_answer": row["baseline_answer"],
            "baseline_rating": row["baseline_rating"],
            "baseline_reason": row["baseline_reason"],
            "candidate_rating": row["candidate_rating"],
            "candidate_reason": row["candidate_reason"],
            "verdict": _json_value(row["verdict_json"]),
        })
        regression.append(example)
    write_jsonl(package_dir / "data" / "train.jsonl", training)
    write_jsonl(package_dir / "data" / "test.jsonl", testing)
    write_jsonl(package_dir / "data" / "regression.jsonl", regression)
    (package_dir / "data" / "README.md").write_text(
        "# WikiTron data\n\n"
        "- `train.jsonl`: exact LoRA revision examples used for training.\n"
        "- `test.jsonl`: testing prompts, candidate answers, baseline answers, ratings, and evidence.\n"
        "- `regression.jsonl`: capability regression prompts and paired results.\n",
        encoding="utf-8",
    )


def _speed_card(speed: Mapping[str, Any]) -> str:
    lines = [
        "## Speed measurements", "",
        "Wall-clock time around each model completion. Tokens/second uses API token usage when available.",
        "AGENTS/RAG and LoRA timings include Wikipedia retrieval; retrieval-only means are in `evaluation.json`.",
        "", "| Phase | Prompts | Mean seconds/prompt | Tokens/second |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in (("baseline", "Baseline test"), ("agents_rag", "AGENTS/RAG test"), ("lora", "LoRA test")):
        phase = speed.get(key, {})
        if phase.get("status") == "measured":
            tokens = phase.get("tokens_per_second")
            token_text = f"{tokens:.2f}" if isinstance(tokens, (int, float)) else "not reported"
            lines.append(
                f"| {label} | {phase['prompts']} | {phase['mean_seconds_per_prompt']:.3f} | {token_text} |"
            )
        else:
            lines.append(f"| {label} | 0 | n/a | n/a |")
    lines.extend(["", "Machine-readable measurements are included in `evaluation.json` and `package-manifest.json`.", ""])
    return "\n".join(lines)


def _model_card(
    repo_id: str,
    run: Mapping[str, Any],
    regression: Mapping[str, Any],
    adapter_name: str,
    license_id: str,
    base_model: str,
    model_name: str,
    input_model: str,
    speed: Mapping[str, Any],
    training_categories: Sequence[str] = (),
) -> str:
    metadata = [
        "---", "language:", "  - en", "tags:", "  - gguf", "  - lora", "  - rag",
        "  - wikipedia", f"license: {license_id}", "pipeline_tag: text-generation",
    ]
    if base_model:
        metadata.extend([f"base_model: {json.dumps(base_model)}", "base_model_relation: adapter"])
    metadata.extend([
        "model-index:", "  - name: " + json.dumps(model_name), "    results:", "      - task:",
        "          type: text-generation", "        dataset:",
        "          name: WikiTron main training evaluation", "          type: wikitron-main-training",
        "        metrics:", "          - name: Baseline mean correctness",
        "            type: baseline_mean", f"            value: {run['baseline_mean']}",
        "          - name: AGENTS/RAG mean correctness", "            type: candidate_mean",
        f"            value: {run['candidate_mean']}", "---", "",
    ])
    speed_section = _speed_card(speed)
    return "\n".join(metadata) + f"""# {model_name}

Hugging Face repository: `{repo_id}`.

A GGUF LoRA adapter for Wikipedia-grounded, AGENTS-guided question answering. The adapter is
`{adapter_name}`; the base GGUF checkpoint is required and is not modified by this package.
The training input checkpoint was `{input_model}`.

## Evaluation

Run ID: `{run['id']}`. Both the improvement and capability non-regression gates passed.

| Metric | Baseline | AGENTS/RAG |
| --- | ---: | ---: |
| Mean correctness | {run['baseline_mean']:.2f} | {run['candidate_mean']:.2f} |
| Population standard deviation | {run['baseline_std_dev']:.2f} | {run['candidate_std_dev']:.2f} |

The improvement minimum was {run['improvement_threshold']:.2f}. The capability regression
minimum was {regression['threshold']:.2f}; its candidate mean was {regression['candidate_mean']:.2f}
versus baseline {regression['baseline_mean']:.2f}. Full per-prompt results are in
`data/test.jsonl` and `data/regression.jsonl`, and summary metrics are in `evaluation.json`.

{speed_section}
## Training and testing data

- `data/train.jsonl` contains the exact revision prompts and assistant answers used for LoRA training.
- `data/test.jsonl` contains testing prompts, reference answers, baseline/candidate answers,
  validator ratings, reasons, sources, and retrieval evidence.
- `data/regression.jsonl` contains capability regression prompts and paired ratings.
- `categories.json` records the exact categories used for training and RAG corpus selection.
- `prompts/training.md` and `prompts/testing.md` document the exact prompt policies.
- `AGENTS.md` is the AGENTS/RAG policy used by the candidate run.

## Training categories

The LoRA training questions and final benchmark selection used these categories:
{', '.join(training_categories) if training_categories else 'not recorded'}.

## Local Wikipedia RAG

`rag/install.py` rebuilds the exact source bundle recorded in `rag/manifest.json`. It uses the
saved source URLs and article limit, or the included RAG file when one was supplied. Install the
pinned GraphRAG dependency and run:

```bash
python -m pip install -r rag/requirements.txt
python rag/install.py --workspace ./rag-workspace
```

GraphRAG indexing requires `GRAPHRAG_API_KEY` or the configured `api_base`. See `rag/README.md`.

## Serving

```bash
llama-server -m /path/to/base.gguf --lora /path/to/{adapter_name}
```

The trainer revision used for this adapter was `{LLAMA_TQ_REVISION}`. See `prompts/` for the
training and testing prompts and `evaluation.json` for machine-readable results.

## Pre-publish benchmarks

When benchmark artifacts were supplied, `benchmarks/` contains the machine-readable results and
Python-generated SVG comparison graphs. The trained model name and input checkpoint are recorded
in `package-manifest.json`.

## Limitations

Validator ratings are model-based evaluations, not independent human ground truth. The RAG index
requires local storage and the configured embedding/completion services. The base model and any
API credentials are not included in this repository.

## License

See `LICENSE`.
"""


def _write_license(package_dir: Path, license_id: str) -> None:
    if license_id == "mit":
        text = """MIT License

Copyright (c) 2026 jindra12

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
    else:
        text = f"License: {license_id}\nSee the WikiTron source repository for the license terms.\n"
    (package_dir / "LICENSE").write_text(text, encoding="utf-8")


def build_package(
    *,
    repo_id: str,
    adapter_path: str | Path,
    database_path: str | Path,
    output_dir: str | Path,
    rag_config: RagConfig,
    rag_workspace: str | Path | None = None,
    rag_file: str | Path | None = None,
    rag_repo_id: str = "",
    run_id: int | None = None,
    agents_policy: str = "",
    base_model: str = "",
    model_name: str = "",
    input_model: str = "",
    benchmark_dir: str | Path | None = None,
    license_id: str = "mit",
) -> dict[str, Any]:
    """Stage a complete model repository without uploading it."""

    validate_repo_id(repo_id)
    if base_model:
        validate_repo_id(base_model)
    if rag_repo_id:
        validate_repo_id(rag_repo_id)
    if not LICENSE_PATTERN.fullmatch(license_id):
        raise ValueError("invalid license identifier")
    adapter, database = _resolve(adapter_path), _resolve(database_path)
    if not adapter.is_file():
        raise ValueError(f"LoRA adapter not found: {adapter}")
    if not database.is_file():
        raise ValueError(f"results database not found: {database}")
    workspace = _resolve(rag_workspace) if rag_workspace is not None else None
    included = _resolve(rag_file) if rag_file is not None else None
    rag_manifest, workspace, included = _rag_manifest(rag_config, workspace, included)
    run, results, regression, regression_results = _load_passed_run(database, run_id)
    training_categories = _training_categories(run)
    speed = collect_speed(results, regression_results)
    model_name = model_name or run["candidate_model"]
    input_model = input_model or run["baseline_model"]
    if not model_name.strip() or not input_model.strip():
        raise ValueError("trained model name and input model are required")
    benchmarks = _resolve(benchmark_dir) if benchmark_dir is not None else None
    if benchmarks is not None and not benchmarks.is_dir():
        raise ValueError(f"benchmark directory not found: {benchmarks}")
    policy = agents_policy or run.get("agents_policy", "") or (
        _root() / "AGENTS.md"
    ).read_text(encoding="utf-8").strip()
    if not policy:
        raise ValueError("AGENTS policy cannot be empty")

    output_root = _resolve(output_dir)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    package_dir = output_root / repo_id.split("/", 1)[1]
    rag_input = included
    if rag_input is None and workspace is not None:
        candidate = workspace / "input" / "wikipedia.jsonl"
        if candidate.is_file():
            rag_input = candidate
    required = adapter.stat().st_size + (included.stat().st_size if included else 0)
    if rag_repo_id and rag_input is not None:
        required += rag_input.stat().st_size
    usage = shutil.disk_usage(output_root if output_root.exists() else output_root.parent)
    if usage.free < required + usage.total * 0.20:
        raise ValueError("publishing would leave less than 20% free SSD space")
    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True)
    packaged_adapter = package_dir / adapter.name
    shutil.copy2(adapter, packaged_adapter)
    _export_data(package_dir, results, regression_results, policy)
    _write_json(
        package_dir / "categories.json",
        _category_payload(
            training_categories, rag_manifest.get("config", {}).get("categories", [])
        ),
    )
    (package_dir / "AGENTS.md").write_text(policy + "\n", encoding="utf-8")
    prompts = package_dir / "prompts"
    prompts.mkdir()
    (prompts / "validator-system-prompt.txt").write_text(VALIDATOR_SYSTEM_PROMPT + "\n", encoding="utf-8")
    (prompts / "training.md").write_text(
        "# Training prompt\n\nThe exact AGENTS policy is in `../AGENTS.md`. Each row in "
        "`../data/train.jsonl` contains the original question, previous baseline answer, "
        "revision instruction, and AGENTS/RAG assistant answer.\n", encoding="utf-8",
    )
    (prompts / "testing.md").write_text(
        "# Testing prompt\n\nValidator system prompt:\n\n" + VALIDATOR_SYSTEM_PROMPT
        + "\n\nEach row in `../data/test.jsonl` contains the testing prompt, reference answer, "
        "baseline and candidate answers, and validator verdicts.\n", encoding="utf-8",
    )
    if benchmarks is not None:
        benchmark_output = package_dir / "benchmarks"
        benchmark_output.mkdir()
        copied = 0
        for source in sorted(benchmarks.iterdir()):
            if source.is_file() and source.suffix in {".json", ".svg", ".md", ".csv"}:
                shutil.copy2(source, benchmark_output / source.name)
                copied += 1
        if not copied:
            raise ValueError("benchmark directory contains no JSON, SVG, Markdown, or CSV artifacts")

    rag_dir = package_dir / "rag"
    rag_dir.mkdir()
    shutil.copy2(Path(__file__).with_name("rag_installer.py"), rag_dir / "install.py")
    shutil.copy2(Path(__file__).with_name("graphrag_compat.py"), rag_dir / "graphrag_compat.py")
    shutil.copy2(Path(__file__).with_name("item_checkpoints.py"), rag_dir / "item_checkpoints.py")
    shutil.copy2(Path(__file__).with_name("progress.py"), rag_dir / "progress.py")
    (rag_dir / "install.py").chmod(0o755)
    _write_json(rag_dir / "manifest.json", rag_manifest)
    (rag_dir / "requirements.txt").write_text(
        "graphrag @ git+https://github.com/microsoft/graphrag.git@" + GRAPHRAG_REVISION
        + "#subdirectory=packages/graphrag\n", encoding="utf-8",
    )
    if included is not None:
        destination = rag_dir / rag_manifest["included_file"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(included, destination)
    if workspace is not None:
        for name in ("source.json", "conversion.json", "index.json"):
            source = workspace / name
            if source.exists():
                shutil.copy2(source, rag_dir / name)
        settings = workspace / "settings.yaml"
        if settings.exists():
            text = re.sub(r"(?m)^(\s*api_key:\s*).*$", r"\1${GRAPHRAG_API_KEY}",
                          settings.read_text(encoding="utf-8"))
            (rag_dir / "settings.yaml").write_text(text, encoding="utf-8")
    (rag_dir / "README.md").write_text(
        "# Exact Wikipedia RAG installer\n\n"
        "Install the pinned GraphRAG dependency, then run `python rag/install.py`. "
        "The manifest records the exact source URLs, article limit, models, and method. "
        "If `included_file` is set, that file is used instead of downloading sources.\n",
        encoding="utf-8",
    )

    evaluation = {
        "run_id": run["id"], "created_at": run["created_at"],
        "model_name": model_name, "input_model": input_model,
        "baseline_model": run["baseline_model"], "candidate_model": run["candidate_model"],
        "validator_model": run["validator_model"],
        "training_categories": training_categories,
        "baseline": {"mean": run["baseline_mean"], "std_dev": run["baseline_std_dev"]},
        "candidate": {"mean": run["candidate_mean"], "std_dev": run["candidate_std_dev"]},
        "improvement_threshold": run["improvement_threshold"], "improvement_passed": True,
        "regression": {
            "run_id": regression["id"],
            "baseline": {"mean": regression["baseline_mean"], "std_dev": regression["baseline_std_dev"]},
            "candidate": {"mean": regression["candidate_mean"], "std_dev": regression["candidate_std_dev"]},
            "threshold": regression["threshold"], "passed": True,
        },
        "criteria": {"improvement": True, "non_regression": True},
        "speed": speed,
    }
    _write_json(package_dir / "evaluation.json", evaluation)
    (package_dir / ".gitattributes").write_text(
        "*.gguf filter=lfs diff=lfs merge=lfs -text\n"
        "*.jsonl filter=lfs diff=lfs merge=lfs -text\n"
        "*.xml.bz2 filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8",
    )
    _write_license(package_dir, license_id)
    (package_dir / "README.md").write_text(
        _model_card(
            repo_id, run, regression, adapter.name, license_id, base_model, model_name, input_model,
            speed, training_categories,
        ), encoding="utf-8"
    )
    _write_json(package_dir / "package-manifest.json", {
        "repo_id": repo_id, "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run["id"], "model_name": model_name, "input_model": input_model,
        "training_categories": training_categories,
        "adapter": {"file": adapter.name, "sha256": _sha256(adapter)},
        "rag": rag_manifest,
        "rag_dataset_repo_id": rag_repo_id or None,
        "speed": speed,
    })
    result = {"package_dir": package_dir, "repo_id": repo_id, "run_id": run["id"]}
    if rag_repo_id:
        result["rag_package_dir"] = _stage_rag_dataset(
            output_root=output_root,
            repo_id=rag_repo_id,
            workspace=workspace,
            included=included,
            rag_manifest=rag_manifest,
            training_categories=training_categories,
        )
        result["rag_repo_id"] = rag_repo_id
    return result


def publish_package(
    *,
    upload: bool = True,
    private: bool = False,
    hf_executable: str = "hf",
    **kwargs: Any,
) -> dict[str, Any]:
    """Stage a package and optionally upload it with the official Hugging Face CLI."""

    result = build_package(**kwargs)
    result["uploaded"] = False
    result["rag_uploaded"] = False
    if not upload:
        return result
    executable = shutil.which(hf_executable)
    if executable is None:
        raise ValueError("Hugging Face CLI 'hf' was not found; install it or use --dry-run")
    repo_id = result["repo_id"]
    command = [
        executable, "upload", repo_id, str(result["package_dir"]), ".",
        "--repo-type", "model", "--commit-message", f"Publish {repo_id}",
    ]
    if private:
        command.append("--private")
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"Hugging Face upload failed: {exc}") from exc
    result.update({"uploaded": True, "url": f"https://huggingface.co/{repo_id}"})
    rag_repo_id = result.get("rag_repo_id", "")
    rag_package_dir = result.get("rag_package_dir")
    result["rag_uploaded"] = False
    if rag_repo_id and rag_package_dir is not None:
        rag_command = [
            executable, "upload", rag_repo_id, str(rag_package_dir), ".",
            "--repo-type", "dataset", "--commit-message", f"Publish Wikipedia RAG {rag_repo_id}",
        ]
        if private:
            rag_command.append("--private")
        try:
            subprocess.run(rag_command, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"Hugging Face RAG dataset upload failed: {exc}") from exc
        result.update({
            "rag_uploaded": True,
            "rag_url": f"https://huggingface.co/datasets/{rag_repo_id}",
        })
    return result
