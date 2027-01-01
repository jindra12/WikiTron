"""Validator-guided Wikipedia category selection and article filtering."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Sequence

from .clients import validator_messages
from .pipeline import extract_json_object

CATEGORY_SUGGESTIONS = (
    "Medicine",
    "Physics",
    "Mathematics",
    "Computer science",
    "History",
    "Geography",
    "Biology",
    "Chemistry",
    "Philosophy",
    "Literature",
    "Economics",
    "Psychology",
    "Engineering",
    "Astronomy",
    "Geology",
    "Law",
    "Politics",
    "Sports",
    "Arts",
    "Religion",
)

_CATEGORY_LINK = re.compile(
    r"\[\[\s*Category\s*:\s*(?P<name>[^\[\]|#]+?)(?:#[^\[\]|]*)?(?:\|[^\[\]]*)?\]\]",
    re.IGNORECASE,
)


def normalize_category(value: str) -> str:
    """Return a canonical category name without a Category: prefix."""

    if not isinstance(value, str):
        raise ValueError("Wikipedia category must be a string")
    category = re.sub(r"^\s*Category\s*:\s*", "", value.strip(), flags=re.IGNORECASE)
    category = re.sub(r"\s+", " ", category.replace("_", " ")).strip()
    if not category or any(character in category for character in "[]|"):
        raise ValueError(f"invalid Wikipedia category: {value!r}")
    return category


def parse_categories(value: str | Sequence[str]) -> tuple[str, ...]:
    """Parse an explicit comma-separated category list; all/none means no filter."""

    if isinstance(value, str):
        if value.strip().casefold() in {"", "all", "none"}:
            return ()
        raw_categories = value.split(",")
    else:
        raw_categories = value
    categories: list[str] = []
    seen: set[str] = set()
    for raw in raw_categories:
        category = normalize_category(str(raw))
        key = category.casefold()
        if key not in seen:
            categories.append(category)
            seen.add(key)
    return tuple(categories)


def article_categories(text: str) -> tuple[str, ...]:
    """Read direct Category links from a Wikipedia wikitext article."""

    categories: list[str] = []
    seen: set[str] = set()
    for match in _CATEGORY_LINK.finditer(text):
        category = normalize_category(match.group("name"))
        key = category.casefold()
        if key not in seen:
            categories.append(category)
            seen.add(key)
    return tuple(categories)


def category_matches(text: str, categories: Sequence[str]) -> bool:
    """Return whether an article belongs to at least one selected category."""

    if not categories:
        return True
    selected = {normalize_category(category).casefold() for category in categories}
    return any(category.casefold() in selected for category in article_categories(text))


def _resolve_database(path: str | Path) -> Path:
    database = Path(path)
    if database.is_absolute():
        return database
    return Path(__file__).resolve().parent.parent / database


def load_weak_areas(database_path: str | Path, limit: int = 20) -> list[str]:
    """Load lowest-rated subject/ability names from the latest completed run."""

    if limit <= 0:
        raise ValueError("weak-area limit must be positive")
    database = _resolve_database(database_path)
    if not database.exists():
        return []
    connection = sqlite3.connect(database)
    try:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        if {"main_training_runs", "main_training_results"}.issubset(tables):
            run = connection.execute(
                """
                SELECT r.id FROM main_training_runs r
                WHERE r.status = 'completed'
                  AND EXISTS (SELECT 1 FROM main_training_results x WHERE x.run_id = r.id)
                ORDER BY r.id DESC LIMIT 1
                """
            ).fetchone()
            if run is not None:
                rows = connection.execute(
                    """
                    SELECT category FROM main_training_results
                    WHERE run_id = ?
                    GROUP BY category
                    ORDER BY AVG(baseline_rating), category
                    LIMIT ?
                    """,
                    (run[0], limit),
                ).fetchall()
                return [str(row[0]) for row in rows]
        if {"capability_runs", "capability_results"}.issubset(tables):
            run = connection.execute(
                """
                SELECT r.id FROM capability_runs r
                WHERE r.status = 'completed'
                  AND EXISTS (SELECT 1 FROM capability_results x WHERE x.run_id = r.id)
                ORDER BY r.id DESC LIMIT 1
                """
            ).fetchone()
            if run is not None:
                rows = connection.execute(
                    """
                    SELECT ability FROM capability_results
                    WHERE run_id = ?
                    GROUP BY ability
                    ORDER BY AVG(baseline_rating), ability
                    LIMIT ?
                    """,
                    (run[0], limit),
                ).fetchall()
                return [str(row[0]) for row in rows]
    except sqlite3.Error as exc:
        raise ValueError(f"could not read weak areas from {database}: {exc}") from exc
    finally:
        connection.close()
    return []


def build_category_selection_prompt(
    count: int,
    weak_areas: Sequence[str],
    *,
    model_name: str = "tested model",
    rag_config: Any = None,
    time_budget_hours: float | None = None,
) -> str:
    """Ask the validator to map saved weaknesses to Wikipedia categories."""

    if count <= 0:
        raise ValueError("category count must be positive")
    if not weak_areas:
        raise ValueError("weak areas are required for category selection")
    weak_text = ", ".join(weak_areas)
    suggestions = ", ".join(CATEGORY_SUGGESTIONS)
    if time_budget_hours is None and rag_config is not None:
        time_budget_hours = getattr(rag_config, "rag_time_budget_hours", None)
    budget_text = ""
    if time_budget_hours is not None:
        budget_text = (
            f" The RAG indexing budget is {float(time_budget_hours):g} hours. "
            "Order the categories by priority and choose a corpus that can fit that budget."
        )
    settings_text = ""
    if rag_config is not None:
        settings = {
            name: getattr(rag_config, name)
            for name in (
                "articles", "chunk_size", "chunk_overlap", "chunk_encoding_model",
                "embedding_batch_size", "max_gleanings", "method", "concurrent_requests",
            )
            if hasattr(rag_config, name)
        }
        settings_text = " Use these RAG settings when choosing topics: " + json.dumps(
            settings, sort_keys=True
        ) + "."
    return (
        f"You are the WikiTron validator. Select exactly {count} English Wikipedia categories "
        f"for {model_name}. The model's weakest saved areas, lowest rated first, are: {weak_text}. "
        "Choose categories that would most improve its weakest answers. Suggested categories are: "
        f"{suggestions}. You may choose another valid English Wikipedia category when appropriate."
        + budget_text
        + settings_text
        + " Return only a JSON object with a 'categories' list containing exactly the requested "
        "number of unique, non-empty category names. Do not include the 'Category:' prefix.\n"
    )


def parse_category_selection(text: str, expected_count: int) -> tuple[str, ...]:
    """Validate the validator's category-selection JSON response."""

    value = extract_json_object(text)
    raw_categories = value.get("categories")
    if not isinstance(raw_categories, list) or len(raw_categories) != expected_count:
        raise ValueError(f"validator must return exactly {expected_count} categories")
    categories = parse_categories(raw_categories)
    if len(categories) != expected_count:
        raise ValueError("validator returned duplicate categories")
    return categories


def select_categories(
    client: Any,
    count: int,
    database_path: str | Path,
    *,
    model_name: str = "tested model",
    weak_areas: Sequence[str] | None = None,
    rag_config: Any = None,
    time_budget_hours: float | None = None,
) -> tuple[str, ...]:
    """Ask the validator to choose categories using saved model weaknesses."""

    if count <= 0:
        raise ValueError("category count must be positive")
    if client is None:
        raise ValueError("automatic category selection requires a validator client")
    areas = load_weak_areas(database_path)
    if not areas and weak_areas is not None:
        areas = list(weak_areas)
    response = client.complete(
        validator_messages(build_category_selection_prompt(
            count,
            areas,
            model_name=model_name,
            rag_config=rag_config,
            time_budget_hours=time_budget_hours,
        )),
        max_tokens=None,
        temperature=0.0,
    )
    return parse_category_selection(response, count)


def _repo_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parent.parent / path


def _training_workspace(config: Any, workspace: str | Path | None) -> Path:
    if workspace is not None:
        return _repo_path(workspace)
    root = _repo_path(config.root)
    return root / config.size


def resolve_training_categories(
    config: Any,
    *,
    validator_client: Any,
    database_path: str | Path,
    model_name: str,
    workspace: str | Path | None = None,
    weak_areas: Sequence[str] | None = None,
) -> tuple[tuple[str, ...], str]:
    """Resolve the corpus categories that must also guide training questions.

    A saved auto selection is reused so training and the RAG index always describe
    the same corpus. If no selection exists yet, the validator chooses categories
    from the model's saved weaknesses (or the supplied fallback weak areas).
    """

    category = config.category.strip().casefold()
    if category in {"all", "none"}:
        return (), "all"
    if category != "auto":
        return parse_categories(config.category), "explicit"

    workspace_path = _training_workspace(config, workspace)
    marker = workspace_path / "conversion.json"
    if marker.is_file():
        try:
            saved = json.loads(marker.read_text(encoding="utf-8"))
            saved_categories = parse_categories(saved.get("categories", []))
            if (
                str(saved.get("category", "")).strip().casefold() == category
                and saved.get("category_count") == config.category_count
                and len(saved_categories) == config.category_count
            ):
                return saved_categories, "saved"
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass

    categories = select_categories(
        validator_client,
        config.category_count,
        database_path,
        model_name=model_name,
        weak_areas=weak_areas,
        rag_config=config,
    )
    return categories, "auto"


def parse_run_categories(value: Any) -> tuple[str, ...]:
    """Decode the JSON category list stored on a training run."""

    if not value:
        return ()
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return ()
    if not isinstance(value, list):
        return ()
    try:
        return parse_categories(value)
    except (ValueError, TypeError):
        return ()


def load_run_categories(
    database_path: str | Path, run_id: int | None = None
) -> tuple[str, ...]:
    """Load the category list saved on a current main-training run."""

    database = _resolve_database(database_path)
    if not database.exists():
        return ()
    connection = sqlite3.connect(database)
    try:
        if run_id is None:
            row = connection.execute(
                """
                SELECT categories FROM main_training_runs
                WHERE status = 'completed'
                  AND EXISTS (SELECT 1 FROM main_training_results x WHERE x.run_id = main_training_runs.id)
                ORDER BY id DESC LIMIT 1
                """
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT categories FROM main_training_runs WHERE id = ?", (run_id,)
            ).fetchone()
        return parse_run_categories(row[0] if row else None)
    except sqlite3.Error:
        return ()
    finally:
        connection.close()
