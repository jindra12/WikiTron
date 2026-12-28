"""Construction and execution of the pinned GGUF LoRA trainer command."""

from __future__ import annotations

from pathlib import Path

from .config import TrainingConfig
from .resources import run_command


def adapter_path(config: TrainingConfig) -> Path:
    """Return the adapter path produced by llama-finetune's output prefix."""

    return Path(f"{config.output_prefix}.lora.gguf")


def build_trainer_command(config: TrainingConfig) -> list[str]:
    """Build an explicit, shell-free llama-finetune command."""

    config.validate()
    resources = config.resources
    command = [
        config.trainer_path,
        "-m", config.model_path,
        "-f", config.data_path,
        "-o", config.output_prefix,
        "-t", str(resources.threads),
        "-tb", str(resources.threads),
        "-c", str(resources.context_size),
        "-b", str(resources.batch_size),
        "-ub", str(resources.ubatch_size),
        "-ngl", str(resources.gpu_layers),
        "--lora-train-target", config.target_regex,
        "--lora-train-rank", str(config.rank),
        "--lora-train-alpha", str(config.alpha),
        "-opt", config.optimizer,
        "-lr", str(config.learning_rate),
        "--epochs", str(config.epochs),
        "--reasoning", config.reasoning,
        "-fa", config.flash_attention,
        "--val-split", str(config.validation_split),
    ]
    if config.gradient_checkpoint:
        command.append("--grad-checkpoint")
    if config.early_stop:
        command.extend(["--early-stop", str(config.early_stop)])
    if config.stop_after:
        command.extend(["--stop-after", str(config.stop_after)])
    return command


def train(config: TrainingConfig) -> Path:
    """Run training with bounded time and return the expected adapter path."""

    config.validate()
    output = Path(config.output_prefix)
    if not output.is_absolute():
        output = Path(config.working_directory) / output
    output.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        build_trainer_command(config),
        timeout_seconds=config.resources.timeout_seconds,
        cwd=config.working_directory,
    )
    return adapter_path(config)
