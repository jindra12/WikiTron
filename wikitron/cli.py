"""Command-line interface for WikiTron's local training workflow."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from .benchmarks import AA_OMNISCIENCE_DATASET_URL, BenchmarkError, run_prepublish
from .capabilities import run_capability_workflow
from .clients import ChatClient, ClientError, HttpRetriever
from .config import RAG_BUNDLE_SIZES, Settings, load_config
from .main_training import run_main_training
from .data import read_jsonl, write_jsonl
from .pipeline import evaluate_dataset, generate_datasets
from .publish import publish_package
from .rag import RagError, initialize_rag
from .resources import CommandError
from .training import adapter_path, train
from .verifiers import ChatVerifier, CommandVerifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wikitron")
    parser.add_argument("--config", help="JSON or TOML configuration file")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="generate all dataset roles")
    generate.add_argument("--output-dir", default="data")

    train_parser = commands.add_parser("train", help="train a GGUF LoRA adapter")
    train_parser.add_argument("--input-model", help="GGUF checkpoint to train from")
    train_parser.set_defaults(command="train")

    evaluate = commands.add_parser("evaluate", help="evaluate an existing JSONL dataset")
    evaluate.add_argument("--input", required=True)
    evaluate.add_argument("--output", default="artifacts/evaluation.json")
    evaluate.add_argument("--no-retriever", action="store_true")

    run = commands.add_parser("run", help="generate, train, and evaluate in sequence")
    run.add_argument("--output-dir", default="data")
    run.add_argument("--evaluation-output", default="artifacts/evaluation.json")
    run.add_argument("--no-retriever", action="store_true")
    run.add_argument("--input-model", help="GGUF checkpoint to train from")

    init_rag = commands.add_parser("init-rag", help="download Wikipedia and initialize GraphRAG")
    init_rag.add_argument("--size", choices=RAG_BUNDLE_SIZES)
    init_rag.add_argument("--root")
    init_rag.add_argument("--articles", type=int, help="maximum articles; 0 means all selected articles")
    init_rag.add_argument("--dump-url", help="custom Wikimedia XML.bz2 URL instead of shard presets")
    init_rag.add_argument("--model")
    init_rag.add_argument("--embedding-model")
    init_rag.add_argument("--method", choices=("standard", "fast"))
    init_rag.add_argument("--api-base", help="OpenAI-compatible API base URL")
    init_rag.add_argument("--force", action="store_true", help="reconvert and reindex even when current")
    init_rag.add_argument("--skip-download", action="store_true")
    init_rag.add_argument("--skip-index", action="store_true", help="prepare the bundle without running GraphRAG")

    capability_parser = commands.add_parser(
        "capabilities", help="generate and validate a capability regression suite"
    )
    capability_parser.add_argument("--capabilities", help="capabilities the tested model should have")
    capability_parser.add_argument("--count", type=int, help="number of prompts; default: 64")
    capability_parser.add_argument("--batch-size", type=int, help="validator generation batch size")
    capability_parser.add_argument("--database", help="SQLite results path")

    main_train = commands.add_parser(
        "main-train", help="run validator-driven baseline and AGENTS/RAG training"
    )
    main_train.add_argument("--questions", type=int, help="number of questions; default: 3000")
    main_train.add_argument("--batch-size", type=int, help="validator generation batch size")
    main_train.add_argument("--database", help="SQLite results path")
    main_train.add_argument("--output-dir", help="generated dataset directory")
    main_train.add_argument("--input-model", help="GGUF checkpoint to train from")
    main_train.add_argument(
        "--skip-training", action="store_true", help="evaluate models without running the LoRA trainer"
    )
    prepublish_parser = commands.add_parser(
        "prepublish", help="run AA benchmarks and generate comparison graphs"
    )
    prepublish_parser.add_argument("--model-name", required=True, help="name of the trained model")
    prepublish_parser.add_argument("--input-model", help="GGUF checkpoint used for training")
    prepublish_parser.add_argument("--output-dir", default="artifacts/prepublish")
    prepublish_parser.add_argument(
        "--benchmark", dest="benchmarks", action="append", choices=("aa-omniscience", "aa"),
        help="benchmark to run; repeat for multiple benchmarks (default: aa-omniscience)",
    )
    prepublish_parser.add_argument(
        "--aa-command", action="append", default=[],
        help="AA harness command; supports {model_name}, {input_model}, and {output_dir}",
    )
    prepublish_parser.add_argument("--dataset", help="local path or URL for AA-Omniscience CSV")
    prepublish_parser.add_argument("--limit", type=int, help="maximum AA-Omniscience questions")
    prepublish_parser.add_argument("--comparison-count", type=int, default=10)
    prepublish_parser.add_argument("--timeout", type=float, default=3600.0)
    publish_parser = commands.add_parser(
        "publish", help="package and publish a fully passed WikiTron run"
    )
    publish_parser.add_argument("--repo-id", required=True, help="Hugging Face namespace/name")
    publish_parser.add_argument("--run-id", type=int, help="main-training run; default: latest passed run")
    publish_parser.add_argument("--adapter", help="LoRA .lora.gguf path")
    publish_parser.add_argument("--database", help="main-training SQLite results path")
    publish_parser.add_argument("--output-dir", default="artifacts/publish")
    publish_parser.add_argument("--rag-workspace", help="existing exact RAG workspace")
    publish_parser.add_argument("--rag-file", help="include a .jsonl or .xml.bz2 RAG file directly")
    publish_parser.add_argument("--base-model", help="optional Hugging Face base model repo ID")
    publish_parser.add_argument("--model-name", help="trained model name; default: run candidate model")
    publish_parser.add_argument("--input-model", help="GGUF checkpoint used for training")
    publish_parser.add_argument("--benchmark-dir", help="directory containing prepublish results and graphs")
    publish_parser.add_argument("--license", default="mit", help="model-card license identifier")
    publish_parser.add_argument("--private", action="store_true", help="create a private Hub repository")
    publish_parser.add_argument("--dry-run", action="store_true", help="stage the package without uploading")
    return parser


def _write_evaluation(path: str | Path, results: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_validator_client(settings: Settings):
    """Build the validator from its OpenAI-compatible endpoint only."""

    return ChatClient(settings.verifier)


def make_verifier(settings: Settings):
    """Select a configured command verifier or the second chat model."""

    if settings.verifier_command:
        return CommandVerifier(
            settings.verifier_command,
            timeout_seconds=settings.verifier.timeout_seconds,
        )
    validator = make_validator_client(settings)
    return ChatVerifier(validator)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_config(args.config) if args.config else Settings()
        settings.validate()
        if args.command == "prepublish":
            candidate_config = (
                settings.main_training.candidate
                or settings.capabilities.candidate
                or settings.trainee
            )
            result = run_prepublish(
                client=ChatClient(candidate_config),
                validator_client=make_validator_client(settings),
                model_name=args.model_name,
                input_model=args.input_model or settings.training.model_path,
                output_dir=args.output_dir,
                benchmarks=args.benchmarks or ["aa-omniscience"],
                aa_commands=args.aa_command,
                dataset=args.dataset or AA_OMNISCIENCE_DATASET_URL,
                limit=args.limit,
                comparison_count=args.comparison_count,
                timeout_seconds=args.timeout,
            )
            print(f"benchmark results: {result['results_path']}")
            for graph in result["graphs"]:
                print(f"comparison graph: {graph}")
            return 0
        if args.command == "publish":
            training = settings.training
            adapter = args.adapter or str(Path(training.working_directory) / adapter_path(training))
            result = publish_package(
                repo_id=args.repo_id,
                adapter_path=adapter,
                database_path=args.database or settings.main_training.database,
                output_dir=args.output_dir,
                rag_config=settings.rag,
                rag_workspace=args.rag_workspace or str(Path(settings.rag.root) / settings.rag.size),
                rag_file=args.rag_file,
                run_id=args.run_id,
                base_model=args.base_model,
                model_name=args.model_name,
                input_model=args.input_model or settings.training.model_path,
                benchmark_dir=args.benchmark_dir,
                license_id=args.license,
                upload=not args.dry_run,
                private=args.private,
            )
            print(f"package staged at {result['package_dir']}")
            if result["uploaded"]:
                print(f"published {result['url']}")
            else:
                print("dry run: Hugging Face upload skipped")
            return 0
        if args.command == "main-train":
            overrides = {
                name: value
                for name in ("batch_size", "database", "output_dir")
                if (value := getattr(args, name)) is not None
            }
            if args.questions is not None:
                overrides["question_count"] = args.questions
            main_config = replace(settings.main_training, **overrides)
            baseline_config = main_config.baseline or settings.trainee
            candidate_config = (
                main_config.candidate or settings.capabilities.candidate or settings.trainee
            )
            validator = make_validator_client(settings)
            result = run_main_training(
                ChatClient(baseline_config),
                ChatClient(candidate_config),
                validator,
                HttpRetriever(settings.retriever),
                main_config,
                capability_config=settings.capabilities,
                training_config=None if args.skip_training else replace(
                    settings.training, model_path=args.input_model or settings.training.model_path
                ),
            )
            print(
                f"main training run {result['run_id']}: "
                f"baseline {result['baseline']['mean']:.2f} ± {result['baseline']['std_dev']:.2f}, "
                f"AGENTS/RAG {result['candidate']['mean']:.2f} ± {result['candidate']['std_dev']:.2f}; "
                f"improvement minimum {result['improvement_threshold']:.2f}"
            )
            print(f"improvement gate {'passed' if result['improvement_passed'] else 'failed'}")
            if result["regression"] is not None:
                regression = result["regression"]
                print(
                    f"64-script regression gate {'passed' if regression['passed'] else 'failed'}; "
                    f"minimum {regression['threshold']:.2f}"
                )
            print(f"stored results in {result['database']}")
            return 0 if result["passed"] else 1
        if args.command == "capabilities":
            overrides = {
                name: value
                for name in ("capabilities", "count", "batch_size", "database")
                if (value := getattr(args, name)) is not None
            }
            capability_config = replace(settings.capabilities, **overrides)
            result = run_capability_workflow(
                ChatClient(capability_config.baseline or settings.trainee),
                ChatClient(capability_config.candidate or settings.trainee),
                make_validator_client(settings),
                capability_config,
            )
            print(
                f"capability run {result['run_id']}: "
                f"baseline {result['baseline']['mean']:.2f} ± {result['baseline']['std_dev']:.2f}, "
                f"candidate {result['candidate']['mean']:.2f} ± {result['candidate']['std_dev']:.2f}; "
                f"minimum {result['threshold']:.2f}"
            )
            print(f"rating gate {'passed' if result['passed'] else 'failed'}")
            print(f"stored results in {result['database']}")
            return 0 if result["passed"] else 1
        if args.command == "init-rag":
            overrides = {
                name: value
                for name in (
                    "size",
                    "root",
                    "articles",
                    "dump_url",
                    "model",
                    "embedding_model",
                    "method",
                    "api_base",
                )
                if (value := getattr(args, name)) is not None
            }
            result = initialize_rag(
                replace(settings.rag, **overrides),
                force=args.force,
                skip_download=args.skip_download,
                skip_index=args.skip_index,
            )
            print(f"Wikipedia RAG workspace: {result['workspace']}")
            print(f"articles: {result['articles']}")
            if result["downloaded"]:
                print(f"downloaded {result['downloaded']} dump file(s)")
            if result["indexed"]:
                print("GraphRAG index built")
            return 0
        if args.command == "generate":
            datasets = generate_datasets(ChatClient(settings.trainee), settings.datasets)
            output_dir = Path(args.output_dir)
            for name, examples in datasets.items():
                filename = "train.jsonl" if name == "training" else f"{name}.jsonl"
                write_jsonl(output_dir / filename, examples)
                print(f"wrote {len(examples)} {name} examples to {output_dir / filename}")
            return 0
        if args.command == "train":
            training_config = replace(
                settings.training, model_path=args.input_model or settings.training.model_path
            )
            adapter = train(training_config)
            print(f"training finished; expected adapter: {adapter}")
            return 0
        if args.command == "evaluate":
            examples = read_jsonl(args.input)
            verifier = make_verifier(settings)
            retriever = None if args.no_retriever else HttpRetriever(settings.retriever)
            results = evaluate_dataset(verifier, examples, retriever)
            _write_evaluation(args.output, results)
            print(f"wrote {len(results)} evaluations to {args.output}")
            return 0
        if args.command == "run":
            output_dir = Path(args.output_dir)
            datasets = generate_datasets(ChatClient(settings.trainee), settings.datasets)
            for name, examples in datasets.items():
                filename = "train.jsonl" if name == "training" else f"{name}.jsonl"
                write_jsonl(output_dir / filename, examples)
            training = replace(
                settings.training,
                data_path=str(output_dir / "train.jsonl"),
                model_path=args.input_model or settings.training.model_path,
            )
            adapter = train(training)
            verifier = make_verifier(settings)
            retriever = None if args.no_retriever else HttpRetriever(settings.retriever)
            results = evaluate_dataset(verifier, datasets["final_validation"], retriever)
            _write_evaluation(args.evaluation_output, results)
            print(f"training finished; expected adapter: {adapter}")
            print(f"wrote {len(results)} evaluations to {args.evaluation_output}")
            return 0
        parser.error(f"unknown command: {args.command}")
    except (BenchmarkError, ClientError, CommandError, OSError, ValueError, RagError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
