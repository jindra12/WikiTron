"""Command-line interface for WikiTron's local training workflow."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from .clients import ChatClient, ClientError, HttpRetriever
from .config import RAG_BUNDLE_SIZES, Settings, load_config
from .data import read_jsonl, write_jsonl
from .pipeline import evaluate_dataset, generate_datasets
from .rag import RagError, initialize_rag
from .resources import CommandError
from .training import train
from .verifiers import ChatVerifier, CommandVerifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wikitron")
    parser.add_argument("--config", help="JSON or TOML configuration file")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="generate all dataset roles")
    generate.add_argument("--output-dir", default="data")

    train_parser = commands.add_parser("train", help="train a GGUF LoRA adapter")
    train_parser.set_defaults(command="train")

    evaluate = commands.add_parser("evaluate", help="evaluate an existing JSONL dataset")
    evaluate.add_argument("--input", required=True)
    evaluate.add_argument("--output", default="artifacts/evaluation.json")
    evaluate.add_argument("--no-retriever", action="store_true")

    run = commands.add_parser("run", help="generate, train, and evaluate in sequence")
    run.add_argument("--output-dir", default="data")
    run.add_argument("--evaluation-output", default="artifacts/evaluation.json")
    run.add_argument("--no-retriever", action="store_true")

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
    return parser


def _write_evaluation(path: str | Path, results: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_verifier(settings: Settings):
    """Select a configured command verifier or the second chat model."""

    if settings.verifier_command:
        return CommandVerifier(
            settings.verifier_command,
            timeout_seconds=settings.verifier.timeout_seconds,
        )
    return ChatVerifier(ChatClient(settings.verifier))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_config(args.config) if args.config else Settings()
        settings.validate()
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
            adapter = train(settings.training)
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
            training = replace(settings.training, data_path=str(output_dir / "train.jsonl"))
            adapter = train(training)
            verifier = make_verifier(settings)
            retriever = None if args.no_retriever else HttpRetriever(settings.retriever)
            results = evaluate_dataset(verifier, datasets["final_validation"], retriever)
            _write_evaluation(args.evaluation_output, results)
            print(f"training finished; expected adapter: {adapter}")
            print(f"wrote {len(results)} evaluations to {args.evaluation_output}")
            return 0
        parser.error(f"unknown command: {args.command}")
    except (ClientError, CommandError, OSError, ValueError, RagError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
