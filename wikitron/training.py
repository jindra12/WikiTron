"""Construction and execution of the pinned GGUF LoRA trainer command."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path

from .config import TrainingConfig
from .model_input import resolve_model_input
from .resources import CommandError, run_command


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


def checkpoint_exists(config: TrainingConfig) -> bool:
    """Return whether the trainer has a resumable adapter and position state."""

    output = Path(config.output_prefix)
    if not output.is_absolute():
        output = Path(config.working_directory) / output
    return Path(f"{output}.state").is_file() and Path(f"{output}.lora.gguf").is_file()


def _prepare_config(config: TrainingConfig) -> TrainingConfig:
    """Resolve and validate the input before constructing the trainer command."""

    config.validate()
    result = resolve_model_input(
        config.model_path,
        model_file=config.model_file,
        revision=config.model_revision,
        output_root=config.model_output_dir,
        inference_binary=config.inference_binary,
        resources=config.resources,
        validate=not config.skip_model_validation,
        download_timeout_seconds=config.resources.timeout_seconds,
        validation_timeout_seconds=min(300.0, config.resources.timeout_seconds),
    )
    return replace(config, model_path=str(result.path))


def train(config: TrainingConfig) -> Path:
    """Run training with bounded time and return the expected adapter path."""

    config = _prepare_config(config)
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


@dataclass(frozen=True)
class TrainingRunResult:
    """Result of a trainer invocation, including a graceful time-window stop."""

    adapter: Path
    completed: bool
    paused: bool
    returncode: int


def train_with_deadline(
    config: TrainingConfig,
    *,
    deadline: float | None = None,
    resume: bool = False,
    log_path: str | Path | None = None,
) -> TrainingRunResult:
    """Run the trainer, sending SIGTERM at the deadline so it can save a resume state."""

    config = _prepare_config(config)
    output = Path(config.output_prefix)
    if not output.is_absolute():
        output = Path(config.working_directory) / output
    output.parent.mkdir(parents=True, exist_ok=True)
    command = build_trainer_command(config)
    if resume:
        command.append("--resume")
    log_handle = None
    try:
        if log_path is not None:
            log_path = Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_path.open("a", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=config.working_directory,
            stdout=log_handle if log_handle is not None else None,
            stderr=subprocess.STDOUT if log_handle is not None else None,
        )
        paused = False
        while True:
            timeout = None if deadline is None else max(0.0, deadline - time.time())
            try:
                returncode = process.wait(timeout=timeout)
                break
            except subprocess.TimeoutExpired:
                paused = True
                process.terminate()
                try:
                    returncode = process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    returncode = process.wait()
                break
        if paused:
            return TrainingRunResult(adapter_path(config), False, True, returncode)
        if returncode:
            raise CommandError(f"trainer failed with exit code {returncode}")
        return TrainingRunResult(adapter_path(config), True, False, returncode)
    except OSError as exc:
        raise CommandError(f"could not start trainer: {exc}") from exc
    finally:
        if log_handle is not None:
            log_handle.close()
