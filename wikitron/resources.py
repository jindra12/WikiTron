"""Process and resource limits for predictable local runs."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, fields
from typing import Any, Mapping, Sequence


class CommandError(RuntimeError):
    """A bounded command failed or exceeded its time limit."""


@dataclass(frozen=True)
class ResourceLimits:
    """Trainer resource settings; GPU layers 0 means CPU-only."""

    threads: int = 8
    context_size: int = 512
    batch_size: int = 512
    ubatch_size: int = 512
    gpu_layers: int = 99
    timeout_seconds: float = 86400.0

    def validate(self) -> None:
        if self.threads <= 0:
            raise ValueError("threads must be positive")
        if self.context_size <= 0:
            raise ValueError("context_size must be positive")
        if self.batch_size <= 0 or self.ubatch_size <= 0:
            raise ValueError("batch sizes must be positive")
        if self.ubatch_size > self.batch_size:
            raise ValueError("ubatch_size cannot exceed batch_size")
        if self.batch_size > self.context_size:
            raise ValueError("batch_size cannot exceed context_size")
        if self.gpu_layers < 0:
            raise ValueError("gpu_layers cannot be negative")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ResourceLimits":
        known = {item.name for item in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown resource settings: {sorted(unknown)}")
        return cls(**dict(values))


def run_command(
    command: Sequence[str],
    *,
    timeout_seconds: float,
    input_text: str | None = None,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one command without a shell and turn failures into CommandError."""

    if not command:
        raise ValueError("command cannot be empty")
    try:
        completed = subprocess.run(
            list(command),
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=dict(env) if env is not None else None,
            cwd=cwd,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise CommandError(f"command timed out after {timeout_seconds} seconds") from exc
    except OSError as exc:
        raise CommandError(f"could not start command: {exc}") from exc
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise CommandError(f"command failed ({completed.returncode}): {detail}")
    return completed
