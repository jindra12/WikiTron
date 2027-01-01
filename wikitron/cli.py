"""Command-line interface for WikiTron's local training workflow."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from .batch import DEFAULT_BATCH_DIR, BatchError, run_batch
from .benchmarks import AA_OMNISCIENCE_DATASET_URL, BenchmarkError, run_prepublish
from .capabilities import resolve_database_path, run_capability_workflow
from .clients import ChatClient, ClientError
from .config import RAG_BUNDLE_SIZES, Settings, load_config
from .main_training import run_main_training
from .data import read_jsonl, write_jsonl
from .model_input import resolve_model_input
from .pipeline import evaluate_dataset, generate_datasets
from .progress import ProgressReporter, format_progress, load_progress
from .publish import publish_package
from .rag import RagError, initialize_rag
from .rag_categories import load_run_categories, parse_categories
from .resources import CommandError
from .rag_input import RAG_OPTION_FIELDS, make_retriever, retriever_config_from_options
from .schedules import (
    DEFAULT_SCHEDULE_FILE,
    ScheduleError,
    create_schedule,
    get_schedule,
    list_schedules,
    remove_schedule,
    restart_schedule,
    run_due_schedules,
    schedule_status,
    stop_schedule,
    update_schedule,
)
from .rag_process import RagProcessError
from .training import adapter_path, train
from .verifiers import ChatVerifier, CommandVerifier


def _chunk_size(value: str) -> int:
    normalized = value.strip().lower()
    multiplier = 1024 if normalized.endswith("k") else 1
    if multiplier != 1:
        normalized = normalized[:-1]
    try:
        size = int(normalized) * multiplier
    except ValueError as exc:
        raise argparse.ArgumentTypeError("chunk size must be an integer or K-suffixed value") from exc
    if size <= 0:
        raise argparse.ArgumentTypeError("chunk size must be positive")
    return size


def _add_model_options(parser: argparse.ArgumentParser, *, input_required: bool = False) -> None:
    parser.add_argument("--input-model", required=input_required, help="local GGUF path or Hugging Face namespace/repo")
    parser.add_argument("--model-file", help="GGUF filename within a Hugging Face repo")
    parser.add_argument("--model-revision", help="Hugging Face revision, branch, tag, or commit")
    parser.add_argument("--model-output-dir", help="download/cache directory for Hugging Face inputs")
    parser.add_argument("--inference-binary", help="llama-cli binary used for Hello world validation")
    parser.add_argument("--skip-model-validation", action="store_true", help="skip the GGUF Hello world check")


def _add_retriever_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rag-input", help="local RAG file/directory or Hugging Face repo")
    parser.add_argument("--rag-file", help="file to select within a RAG input directory")
    parser.add_argument("--rag-revision", help="Hugging Face revision, branch, tag, or commit")
    parser.add_argument("--rag-repo-type", choices=("auto", "model", "dataset"))
    parser.add_argument("--rag-output-dir", help="Hugging Face RAG download/cache directory")
    parser.add_argument("--rag-index", help="SQLite index path for local RAG input")


def _add_pipeline_options(parser: argparse.ArgumentParser, *, schedule: bool = False) -> None:
    parser.add_argument("--pipeline", choices=("run", "main-train"), default="run")
    _add_model_options(parser)
    parser.add_argument("--no-retriever", action="store_true")
    _add_retriever_options(parser)
    parser.add_argument("--data-dir", default="data", help="generated dataset directory")
    parser.add_argument("--questions", type=int, help="number of validator questions")
    parser.add_argument("--batch-size", type=int, help="validator generation batch size")
    parser.add_argument("--database", help="SQLite results path")
    parser.add_argument("--main-output-dir", help="main-training dataset directory")
    parser.add_argument("--skip-training", action="store_true")
    if schedule:
        parser.add_argument("--batch-output-dir", default=DEFAULT_BATCH_DIR)


def _add_schedule_timing_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--kind", choices=("interval", "once"), default="interval")
    parser.add_argument("--every", help="recurring interval, for example 1h or 2d")
    parser.add_argument("--at", help="ISO start time; required for a one-off schedule")
    parser.add_argument("--for", dest="duration", help="run duration, for example 30m, 1h, or 2d")
    parser.add_argument("--timezone", default="Europe/Prague")
    parser.add_argument("--registry", default=DEFAULT_SCHEDULE_FILE)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wikitron")
    parser.add_argument("--config", help="JSON or TOML configuration file")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="generate all dataset roles")
    generate.add_argument("--output-dir", default="data")

    train_parser = commands.add_parser("train", help="train a GGUF LoRA adapter")
    _add_model_options(train_parser)
    train_parser.set_defaults(command="train")

    prepare_model = commands.add_parser("prepare-model", help="download/locate and validate a GGUF input")
    _add_model_options(prepare_model, input_required=True)

    evaluate = commands.add_parser("evaluate", help="evaluate an existing JSONL dataset")
    evaluate.add_argument("--input", required=True)
    evaluate.add_argument("--output", default="artifacts/evaluation.json")
    evaluate.add_argument("--no-retriever", action="store_true")
    _add_retriever_options(evaluate)

    run = commands.add_parser("run", help="generate, train, and evaluate in sequence")
    run.add_argument("--output-dir", default="data")
    run.add_argument("--evaluation-output", default="artifacts/evaluation.json")
    run.add_argument("--no-retriever", action="store_true")
    _add_retriever_options(run)
    _add_model_options(run)

    init_rag = commands.add_parser("init-rag", help="download Wikipedia and initialize GraphRAG")
    init_rag.add_argument("--size", choices=RAG_BUNDLE_SIZES)
    init_rag.add_argument("--root")
    init_rag.add_argument("--articles", type=int, help="maximum articles; 0 means all selected articles")
    init_rag.add_argument(
        "--rag-time-budget-hours",
        "--time-budget-hours",
        dest="rag_time_budget_hours",
        type=float,
        help="RAG-only corpus planning budget in hours; 0 disables planning (default: 24)",
    )
    init_rag.add_argument(
        "--category",
        help="Wikipedia category, comma-separated categories, all, or auto (default: auto)",
    )
    init_rag.add_argument(
        "--category-count",
        "--categories",
        dest="category_count",
        type=int,
        help="number of categories selected by the validator in auto mode (default: 3)",
    )
    init_rag.add_argument("--dump-url", help="custom Wikimedia XML.bz2 URL instead of shard presets")
    init_rag.add_argument("--model")
    init_rag.add_argument("--embedding-model")
    init_rag.add_argument("--method", choices=("standard", "fast"))
    init_rag.add_argument("--concurrent-requests", type=int, help="GraphRAG concurrent requests (default: 2)")
    init_rag.add_argument(
        "--chunk-size",
        type=_chunk_size,
        help="GraphRAG chunk tokens; accepts integers or K suffixes (default: 256k)",
    )
    init_rag.add_argument(
        "--chunk-overlap",
        type=int,
        help="GraphRAG chunk overlap in tokens (default: 100)",
    )
    init_rag.add_argument(
        "--chunk-encoding-model",
        help="GraphRAG chunk tokenizer (default: o200k_base)",
    )
    init_rag.add_argument(
        "--embedding-batch-size",
        type=int,
        help="GraphRAG embedding batch size (default: 4)",
    )
    init_rag.add_argument(
        "--max-gleanings",
        type=int,
        help="maximum GraphRAG extraction gleanings; 0 disables them (default: 0)",
    )
    init_rag.add_argument(
        "--unobtrusive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="chat-priority RAG supervision (default: automatic for local APIs)",
    )
    init_rag.add_argument("--unobtrusive-router-url", help="llama-swap base URL")
    init_rag.add_argument("--unobtrusive-yield-seconds", type=float, help="yield cooldown in seconds")
    init_rag.add_argument("--unobtrusive-poll-seconds", type=float, help="router polling interval")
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
    _add_model_options(main_train)
    _add_retriever_options(main_train)
    main_train.add_argument("--no-retriever", action="store_true")
    main_train.add_argument(
        "--skip-training", action="store_true", help="evaluate models without running the LoRA trainer"
    )
    prepublish_parser = commands.add_parser(
        "prepublish", help="run AA benchmarks and generate comparison graphs"
    )
    prepublish_parser.add_argument("--model-name", required=True, help="name of the trained model")
    _add_model_options(prepublish_parser)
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
    prepublish_parser.add_argument(
        "--run-id", type=int, help="main-training run whose categories guide benchmark selection"
    )
    prepublish_parser.add_argument(
        "--database", help="main-training SQLite results path; default: configured training database"
    )
    prepublish_parser.add_argument(
        "--category", help="comma-separated benchmark categories; default: categories from the training run"
    )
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
    publish_parser.add_argument(
        "--rag-repo-id",
        help="optional Hugging Face dataset repo ID for publishing the exact Wikipedia RAG bundle",
    )
    publish_parser.add_argument("--base-model", help="optional Hugging Face base model repo ID")
    publish_parser.add_argument("--model-name", help="trained model name; default: run candidate model")
    _add_model_options(publish_parser)
    publish_parser.add_argument("--benchmark-dir", help="directory containing prepublish results and graphs")
    publish_parser.add_argument("--license", default="mit", help="model-card license identifier")
    publish_parser.add_argument("--private", action="store_true", help="create a private Hub repository")
    publish_parser.add_argument("--dry-run", action="store_true", help="stage the package without uploading")

    batch_parser = commands.add_parser("batch", help="run a resumable time-window pipeline")
    _add_pipeline_options(batch_parser)
    batch_parser.add_argument("--start", help="window start HH:MM")
    batch_parser.add_argument("--end", help="window end HH:MM")
    batch_parser.add_argument("--for", dest="duration", help="run for a relative duration such as 30m, 1h, or 2d")
    batch_parser.add_argument("--timezone", default="Europe/Prague")
    batch_parser.add_argument("--output-dir", default=DEFAULT_BATCH_DIR)
    batch_parser.add_argument("--reset", action="store_true", help="discard saved batch progress")
    batch_parser.add_argument("--wait", action="store_true", help="wait for the next clock window")

    schedule_parser = commands.add_parser("schedule", help="manage and run batch schedules")
    schedule_commands = schedule_parser.add_subparsers(dest="schedule_command", required=True)
    schedule_add = schedule_commands.add_parser("add", help="create an interval or one-off schedule")
    schedule_add.add_argument("--name", required=True)
    _add_schedule_timing_options(schedule_add)
    _add_pipeline_options(schedule_add, schedule=True)
    schedule_add.add_argument("--managed", action=argparse.BooleanOptionalAction, default=True)
    schedule_list = schedule_commands.add_parser("list", help="list saved schedules")
    schedule_list.add_argument("--registry", default=DEFAULT_SCHEDULE_FILE)
    schedule_show = schedule_commands.add_parser("show", help="show one schedule")
    schedule_show.add_argument("--id", required=True)
    schedule_show.add_argument("--registry", default=DEFAULT_SCHEDULE_FILE)
    schedule_update = schedule_commands.add_parser("update", help="update a saved schedule")
    schedule_update.add_argument("--id", required=True)
    schedule_update.add_argument("--name")
    _add_schedule_timing_options(schedule_update)
    _add_pipeline_options(schedule_update, schedule=True)
    schedule_update.add_argument("--managed", action=argparse.BooleanOptionalAction, default=None)
    schedule_update.add_argument("--enable", dest="enabled", action="store_const", const=True)
    schedule_update.add_argument("--disable", dest="enabled", action="store_const", const=False)
    schedule_update.set_defaults(
        kind=None, every=None, at=None, duration=None, timezone=None, pipeline=None,
        input_model=None, model_file=None, model_revision=None, model_output_dir=None,
        inference_binary=None, skip_model_validation=None, no_retriever=None,
        data_dir=None, questions=None, batch_size=None, database=None,
        main_output_dir=None, skip_training=None, batch_output_dir=None, managed=None,
    )
    schedule_status_parser = schedule_commands.add_parser("status", help="show managed run state")
    schedule_status_parser.add_argument("--id", required=True)
    schedule_status_parser.add_argument("--registry", default=DEFAULT_SCHEDULE_FILE)
    schedule_stop_parser = schedule_commands.add_parser("stop", help="stop a managed run")
    schedule_stop_parser.add_argument("--id", required=True)
    schedule_stop_parser.add_argument("--registry", default=DEFAULT_SCHEDULE_FILE)
    schedule_restart_parser = schedule_commands.add_parser("restart", help="restart a managed run")
    schedule_restart_parser.add_argument("--id", required=True)
    schedule_restart_parser.add_argument("--registry", default=DEFAULT_SCHEDULE_FILE)
    schedule_remove = schedule_commands.add_parser("remove", help="remove a saved schedule")
    schedule_remove.add_argument("--id", required=True)
    schedule_remove.add_argument("--registry", default=DEFAULT_SCHEDULE_FILE)
    schedule_run = schedule_commands.add_parser("run", help="execute all due schedules once")
    schedule_run.add_argument("--registry", default=DEFAULT_SCHEDULE_FILE)

    progress_parser = commands.add_parser("progress", help="read a progress report or worker log")
    progress_parser.add_argument("--file", required=True, help="JSON report or GraphRAG/LoRA log")
    return parser


def _write_evaluation(path: str | Path, results: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(__file__).resolve().parent.parent / path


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


def _training_config(
    settings: Settings, args: argparse.Namespace, *, data_path: str | None = None
):
    overrides = {}
    for name in (
        "model_file", "model_revision", "model_output_dir", "inference_binary",
    ):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    input_model = getattr(args, "input_model", None)
    if input_model is not None:
        overrides["model_path"] = input_model
    if getattr(args, "skip_model_validation", False):
        overrides["skip_model_validation"] = True
    if data_path is not None:
        overrides["data_path"] = data_path
    return replace(settings.training, **overrides)


def _rag_options(args: argparse.Namespace) -> dict[str, str]:
    return {
        name: getattr(args, name)
        for name in RAG_OPTION_FIELDS
        if getattr(args, name) is not None
    }


def _retriever_for_args(settings: Settings, args: argparse.Namespace):
    if getattr(args, "no_retriever", False):
        return None
    return make_retriever(retriever_config_from_options(settings.retriever, vars(args)))


def _batch_configs(settings: Settings, args: argparse.Namespace) -> dict[str, object]:
    overrides = {
        name: value
        for name in ("batch_size", "database")
        if (value := getattr(args, name)) is not None
    }
    if args.main_output_dir is not None:
        overrides["output_dir"] = args.main_output_dir
    if args.questions is not None:
        overrides["question_count"] = args.questions
    return {
        "main_config": replace(settings.main_training, **overrides),
        "training_config": None if args.skip_training else _training_config(settings, args),
        "capability_config": settings.capabilities,
        "input_model": args.input_model,
        "no_retriever": args.no_retriever,
        "data_dir": args.data_dir,
        **_rag_options(args),
    }


def _schedule_options(args: argparse.Namespace) -> dict[str, object]:
    options: dict[str, object] = {}
    for name in (
        "input_model", "model_file", "model_revision", "model_output_dir",
        "inference_binary", "data_dir", "batch_output_dir", "questions",
        "batch_size", "database", "main_output_dir",
    ):
        value = getattr(args, name)
        if value is not None:
            options[name] = value
    for name in ("no_retriever", "skip_training", "skip_model_validation"):
        if getattr(args, name):
            options[name] = True
    options.update(_rag_options(args))
    return options


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "progress":
            print(format_progress(load_progress(args.file)))
            return 0
        settings = load_config(args.config) if args.config else Settings()
        settings.validate()
        if args.command == "prepare-model":
            training = _training_config(settings, args)
            result = resolve_model_input(
                training.model_path,
                model_file=training.model_file,
                revision=training.model_revision,
                output_root=training.model_output_dir,
                inference_binary=training.inference_binary,
                resources=training.resources,
                validate=not training.skip_model_validation,
                download_timeout_seconds=training.resources.timeout_seconds,
                validation_timeout_seconds=min(300.0, training.resources.timeout_seconds),
            )
            print(json.dumps({
                "path": str(result.path),
                "source": result.source,
                "downloaded": result.downloaded,
                "validation": result.validation,
            }, ensure_ascii=False, indent=2))
            return 0
        if args.command == "batch":
            result = run_batch(
                settings,
                pipeline=args.pipeline,
                start=args.start,
                end=args.end,
                duration=args.duration,
                timezone_name=args.timezone,
                output_dir=args.output_dir,
                reset=args.reset,
                wait=args.wait,
                **_batch_configs(settings, args),
            )
            print(f"batch {result['status']}: {result['report']}")
            return 0 if result["status"] != "failed" else 1
        if args.command == "schedule":
            if args.schedule_command == "add":
                record = create_schedule(
                    args.name,
                    path=args.registry,
                    pipeline=args.pipeline,
                    kind=args.kind,
                    every=args.every,
                    at=args.at,
                    duration=args.duration,
                    timezone_name=args.timezone,
                    options=_schedule_options(args),
                    managed=args.managed,
                )
                print(f"created schedule {record['id']}: {record['name']}")
                return 0
            if args.schedule_command == "list":
                records = list_schedules(args.registry)
                print(json.dumps(records, ensure_ascii=False, indent=2))
                return 0
            if args.schedule_command == "show":
                print(json.dumps(get_schedule(args.id, args.registry), ensure_ascii=False, indent=2))
                return 0
            if args.schedule_command == "update":
                updates = {
                    name: value
                    for name, value in {
                        "name": args.name,
                        "enabled": args.enabled,
                        "pipeline": args.pipeline,
                        "kind": args.kind,
                        "every": args.every,
                        "at": args.at,
                        "duration": args.duration,
                        "timezone_name": args.timezone,
                        "managed": args.managed,
                    }.items()
                    if value is not None
                }
                options = _schedule_options(args)
                if options:
                    updates["options"] = options
                record = update_schedule(args.id, path=args.registry, **updates)
                print(json.dumps(record, ensure_ascii=False, indent=2))
                return 0
            if args.schedule_command == "status":
                print(json.dumps(schedule_status(args.id, path=args.registry), ensure_ascii=False, indent=2, default=str))
                return 0
            if args.schedule_command == "stop":
                print(json.dumps(stop_schedule(args.id, path=args.registry), ensure_ascii=False, indent=2, default=str))
                return 0
            if args.schedule_command == "restart":
                print(json.dumps(restart_schedule(settings, args.id, path=args.registry), ensure_ascii=False, indent=2, default=str))
                return 0
            if args.schedule_command == "remove":
                record = remove_schedule(args.id, args.registry)
                print(f"removed schedule {record['id']}: {record['name']}")
                return 0
            if args.schedule_command == "run":
                results = run_due_schedules(settings, path=args.registry)
                if not results:
                    print("no due schedules")
                for result in results:
                    print(f"schedule {result['id']}: {result['status']} ({result['report']})")
                return 0 if all(result["status"] != "failed" for result in results) else 1
        if args.command == "prepublish":
            candidate_config = (
                settings.main_training.candidate
                or settings.capabilities.candidate
                or settings.trainee
            )
            if args.category is not None:
                categories = parse_categories(args.category)
            else:
                categories = load_run_categories(
                    args.database or settings.main_training.database, args.run_id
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
                categories=categories,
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
                rag_repo_id=args.rag_repo_id,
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
                if result.get("rag_uploaded"):
                    print(f"published Wikipedia RAG dataset {result['rag_url']}")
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
            progress = ProgressReporter(
                _repo_path(main_config.output_dir) / "progress.json",
                "main-training",
                echo=True,
            )
            result = run_main_training(
                ChatClient(baseline_config),
                ChatClient(candidate_config),
                validator,
                _retriever_for_args(settings, args),
                main_config,
                capability_config=settings.capabilities,
                training_config=None if args.skip_training else _training_config(settings, args),
                stage_callback=progress.stage_callback,
                rag_config=settings.rag,
                rag_workspace=str(Path(settings.rag.root) / settings.rag.size),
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
            progress = ProgressReporter(
                Path(f"{resolve_database_path(capability_config.database)}.progress.json"),
                "capabilities",
                echo=True,
            )
            result = run_capability_workflow(
                ChatClient(capability_config.baseline or settings.trainee),
                ChatClient(capability_config.candidate or settings.trainee),
                make_validator_client(settings),
                capability_config,
                stage_callback=progress.stage_callback,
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
            rag_config = settings.rag
            if rag_config.use_validator:
                rag_config = replace(
                    rag_config,
                    api_base=settings.verifier.url,
                    model=settings.verifier.model,
                    api_key_env=settings.verifier.api_key_env,
                )
            overrides = {
                name: value
                for name in (
                    "size",
                    "root",
                    "articles",
                    "rag_time_budget_hours",
                    "category",
                    "category_count",
                    "dump_url",
                    "model",
                    "embedding_model",
                    "method",
                    "concurrent_requests",
                    "chunk_size",
                    "chunk_overlap",
                    "chunk_encoding_model",
                    "embedding_batch_size",
                    "max_gleanings",
                    "unobtrusive",
                    "unobtrusive_router_url",
                    "unobtrusive_yield_seconds",
                    "unobtrusive_poll_seconds",
                    "api_base",
                )
                if (value := getattr(args, name)) is not None
            }
            category_model = (
                settings.main_training.candidate
                or settings.capabilities.candidate
                or settings.trainee
            ).model
            result = initialize_rag(
                replace(rag_config, **overrides),
                force=args.force,
                skip_download=args.skip_download,
                skip_index=args.skip_index,
                validator_client=make_validator_client(settings),
                category_database=settings.main_training.database,
                category_model=category_model,
            )
            print(f"Wikipedia RAG workspace: {result['workspace']}")
            print(f"articles: {result['articles']}")
            if result["downloaded"]:
                print(f"downloaded {result['downloaded']} dump file(s)")
            if result["indexed"]:
                print("GraphRAG index built")
            return 0
        if args.command == "generate":
            progress = ProgressReporter(
                _repo_path(args.output_dir) / "progress.json", "dataset-generation", echo=True
            )
            datasets = generate_datasets(
                ChatClient(settings.trainee),
                settings.datasets,
                progress_callback=progress.stage_callback,
            )
            output_dir = Path(args.output_dir)
            for name, examples in datasets.items():
                filename = "train.jsonl" if name == "training" else f"{name}.jsonl"
                write_jsonl(output_dir / filename, examples)
                print(f"wrote {len(examples)} {name} examples to {output_dir / filename}")
            return 0
        if args.command == "train":
            training_config = _training_config(settings, args)
            output = Path(training_config.output_prefix)
            if not output.is_absolute():
                output = _repo_path(training_config.working_directory) / output
            progress = ProgressReporter(Path(f"{output}.progress.json"), "lora", echo=True)
            adapter = train(training_config, progress_callback=progress.write)
            print(f"training finished; expected adapter: {adapter}")
            return 0
        if args.command == "evaluate":
            examples = read_jsonl(args.input)
            verifier = make_verifier(settings)
            retriever = _retriever_for_args(settings, args)
            progress = ProgressReporter(
                Path(f"{_repo_path(args.output)}.progress.json"), "evaluation", echo=True
            )
            results = evaluate_dataset(
                verifier, examples, retriever, progress_callback=progress.stage_callback
            )
            _write_evaluation(args.output, results)
            print(f"wrote {len(results)} evaluations to {args.output}")
            return 0
        if args.command == "run":
            output_dir = Path(args.output_dir)
            progress = ProgressReporter(
                _repo_path(output_dir) / "progress.json", "pipeline", echo=True
            )
            datasets = generate_datasets(
                ChatClient(settings.trainee),
                settings.datasets,
                progress_callback=progress.stage_callback,
            )
            for name, examples in datasets.items():
                filename = "train.jsonl" if name == "training" else f"{name}.jsonl"
                write_jsonl(output_dir / filename, examples)
            training = _training_config(
                settings, args, data_path=str(output_dir / "train.jsonl")
            )
            adapter = train(training, progress_callback=progress.write)
            verifier = make_verifier(settings)
            retriever = _retriever_for_args(settings, args)
            results = evaluate_dataset(
                verifier,
                datasets["final_validation"],
                retriever,
                progress_callback=progress.stage_callback,
            )
            _write_evaluation(args.evaluation_output, results)
            print(f"training finished; expected adapter: {adapter}")
            print(f"wrote {len(results)} evaluations to {args.evaluation_output}")
            return 0
        parser.error(f"unknown command: {args.command}")
    except (BatchError, BenchmarkError, ClientError, CommandError, OSError, RagProcessError, ScheduleError, ValueError, RagError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
