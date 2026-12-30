"""Hugging Face/local GGUF input resolution and usability validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ResourceLimits
from .resources import CommandError, run_command

REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
DEFAULT_INFERENCE_BINARY = "vendor/llama-tq/build/bin/llama-cli"


class ModelInputError(CommandError):
    """A model input could not be located, downloaded, or validated."""


@dataclass(frozen=True)
class ModelInputResult:
    path: Path
    source: str
    downloaded: bool
    validation: dict[str, Any] | None = None


def _root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else _root() / path


def is_huggingface_repo(value: str) -> bool:
    """Return whether a value is an explicit Hugging Face model repo ID."""

    value = value.strip()
    if value.startswith("hf://"):
        value = value[5:]
    return bool(REPO_ID_PATTERN.fullmatch(value))


def _is_local_input(value: str) -> bool:
    path = Path(value)
    return (
        path.is_file()
        or path.suffix.lower() == ".gguf"
        or value.startswith(("/", "./", "../"))
    )


def _download_hf(
    repo_id: str,
    *,
    model_file: str,
    revision: str,
    output_root: str | Path,
    hf_executable: str,
    timeout_seconds: float,
) -> tuple[Path, bool]:
    local_dir = _resolve(output_root) / repo_id.replace("/", "__")
    command = [hf_executable, "download", repo_id]
    if model_file:
        command.append(model_file)
    else:
        command.extend(["--include", "*.gguf"])
    command.extend(["--local-dir", str(local_dir)])
    if revision:
        command.extend(["--revision", revision])
    try:
        run_command(command, timeout_seconds=timeout_seconds)
    except CommandError as exc:
        raise ModelInputError(f"could not download {repo_id}: {exc}") from exc
    if model_file:
        candidate = local_dir / model_file
        if not candidate.is_file():
            matches = sorted(local_dir.rglob(Path(model_file).name))
            if len(matches) == 1:
                candidate = matches[0]
        if not candidate.is_file():
            raise ModelInputError(f"downloaded repo does not contain {model_file}: {local_dir}")
        return candidate, True
    candidates = sorted(path for path in local_dir.rglob("*.gguf") if path.is_file())
    if not candidates:
        raise ModelInputError(f"no GGUF file found in Hugging Face repo {repo_id}")
    if len(candidates) > 1:
        names = ", ".join(str(path.relative_to(local_dir)) for path in candidates)
        raise ModelInputError(
            f"Hugging Face repo {repo_id} contains multiple GGUF files: {names}; "
            "use --model-file to select one"
        )
    return candidates[0], True


def validate_gguf(
    path: str | Path,
    *,
    inference_binary: str | Path = "",
    resources: ResourceLimits | None = None,
    timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    """Check the GGUF header and run a bounded Hello world generation."""

    model_path = _resolve(path)
    if not model_path.is_file():
        raise ModelInputError(f"GGUF file not found: {model_path}")
    with model_path.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise ModelInputError(f"not a GGUF file (bad header): {model_path}")
    binary = _resolve(inference_binary) if inference_binary else _root() / DEFAULT_INFERENCE_BINARY
    if not binary.is_file():
        raise ModelInputError(
            f"GGUF inference binary not found: {binary}; build it with "
            "cmake --build vendor/llama-tq/build --target llama-cli"
        )
    resources = resources or ResourceLimits()
    resources.validate()
    command = [
        str(binary), "-m", str(model_path), "-p", "Hello world",
        "-n", "16", "-c", str(resources.context_size),
        "-t", str(resources.threads), "-ngl", str(resources.gpu_layers),
    ]
    try:
        completed = run_command(command, timeout_seconds=timeout_seconds)
    except CommandError as exc:
        raise ModelInputError(f"GGUF Hello world validation failed: {exc}") from exc
    output = (completed.stdout + completed.stderr).strip()
    if not output:
        raise ModelInputError("GGUF Hello world validation produced no output")
    return {
        "path": str(model_path),
        "prompt": "Hello world",
        "output": output[-2000:],
        "returncode": completed.returncode,
    }


def resolve_model_input(
    value: str,
    *,
    model_file: str = "",
    revision: str = "",
    output_root: str | Path = "models",
    hf_executable: str = "hf",
    inference_binary: str | Path = "",
    resources: ResourceLimits | None = None,
    validate: bool = True,
    download_timeout_seconds: float = 86400.0,
    validation_timeout_seconds: float = 300.0,
) -> ModelInputResult:
    """Resolve a local GGUF path or Hugging Face repo and validate the result."""

    if not isinstance(value, str) or not value.strip():
        raise ModelInputError("model input cannot be empty")
    value = value.strip()
    explicit_hf = value.startswith("hf://")
    if explicit_hf or not _is_local_input(value):
        repo_id = value[5:] if explicit_hf else value
        if not REPO_ID_PATTERN.fullmatch(repo_id):
            raise ModelInputError(
                f"invalid model input {value!r}; use a local GGUF path or namespace/repo"
            )
        if not is_huggingface_repo(repo_id):
            raise ModelInputError(f"invalid Hugging Face repo ID: {repo_id}")
        path, downloaded = _download_hf(
            repo_id,
            model_file=model_file,
            revision=revision,
            output_root=output_root,
            hf_executable=hf_executable,
            timeout_seconds=download_timeout_seconds,
        )
        source = "huggingface"
    else:
        if model_file or revision:
            raise ModelInputError("--model-file and --model-revision are only valid for Hugging Face inputs")
        path = _resolve(value)
        if not path.is_file():
            raise ModelInputError(f"local GGUF file not found: {path}")
        downloaded = False
        source = "local"
    validation = (
        validate_gguf(
            path,
            inference_binary=inference_binary,
            resources=resources,
            timeout_seconds=validation_timeout_seconds,
        )
        if validate
        else None
    )
    return ModelInputResult(path, source, downloaded, validation)
