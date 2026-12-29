"""Small helpers for local, gitignored dotenv credentials."""

from __future__ import annotations

from pathlib import Path


def read_env_file(path: str | Path) -> dict[str, str]:
    """Read simple KEY=VALUE dotenv entries without external dependencies."""

    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    values: dict[str, str] = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").lstrip()
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def write_env_value(path: str | Path, key: str, value: str) -> bool:
    """Create or replace one dotenv value, returning whether it changed."""

    if "\n" in value or "\r" in value:
        raise ValueError("dotenv values cannot contain newlines")
    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    replacement = f"{key}={value}"
    index = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip().removeprefix("export ").split("=", 1)[0].strip() == key
        ),
        None,
    )
    if index is None:
        lines.append(replacement)
    else:
        lines[index] = replacement
    updated = "\n".join(lines) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == updated:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(updated, encoding="utf-8")
    path.chmod(0o600)
    return True
