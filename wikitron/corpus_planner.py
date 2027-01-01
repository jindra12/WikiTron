"""Budgeted Wikipedia corpus planning for GraphRAG initialization."""

from __future__ import annotations

import bz2
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .rag_categories import article_categories, normalize_category

DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_CHUNK_ENCODING_MODEL = "o200k_base"


class CorpusPlanError(RuntimeError):
    """A corpus could not be measured or fitted to the RAG time budget."""


@dataclass(frozen=True)
class CostModel:
    """Measured or estimated seconds for the GraphRAG indexing stages."""

    conversion_seconds_per_article: float = 0.01
    embedding_seconds_per_chunk: float = 1.0
    extraction_seconds_per_token: float = 0.001
    community_seconds_per_chunk: float = 0.1
    overhead_seconds_per_article: float = 0.0

    def validate(self) -> None:
        for name in (
            "conversion_seconds_per_article",
            "embedding_seconds_per_chunk",
            "extraction_seconds_per_token",
            "community_seconds_per_chunk",
            "overhead_seconds_per_article",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"cost model {name} must be a non-negative finite number")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CostModel":
        if not isinstance(value, Mapping):
            raise ValueError("cost profile must be an object")
        nested = value.get("cost_model", value.get("rates", value))
        if not isinstance(nested, Mapping):
            raise ValueError("cost profile rates must be an object")
        names = {
            "conversion_seconds_per_article",
            "embedding_seconds_per_chunk",
            "extraction_seconds_per_token",
            "community_seconds_per_chunk",
            "overhead_seconds_per_article",
        }
        model = cls(**{name: nested[name] for name in names if name in nested})
        model.validate()
        return model

    def to_dict(self) -> dict[str, float]:
        return {
            "conversion_seconds_per_article": self.conversion_seconds_per_article,
            "embedding_seconds_per_chunk": self.embedding_seconds_per_chunk,
            "extraction_seconds_per_token": self.extraction_seconds_per_token,
            "community_seconds_per_chunk": self.community_seconds_per_chunk,
            "overhead_seconds_per_article": self.overhead_seconds_per_article,
        }


DEFAULT_COST_MODEL = CostModel()


@dataclass(frozen=True)
class CorpusArticle:
    id: str
    title: str
    categories: tuple[str, ...]
    tokens: int
    chunks: int
    order: int


@dataclass(frozen=True)
class CorpusPlan:
    article_ids: tuple[str, ...]
    categories: tuple[str, ...]
    articles: int
    tokens: int
    chunks: int
    estimated_seconds: float
    candidate_articles: int
    duplicate_articles: int
    unselected_articles: int
    uncovered_categories: tuple[str, ...]
    chunking: dict[str, Any]
    cost_model: CostModel
    cost_model_source: str
    signature: str
    time_budget_hours: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "signature": self.signature,
            "categories": list(self.categories),
            "article_ids": list(self.article_ids),
            "articles": self.articles,
            "tokens": self.tokens,
            "chunks": self.chunks,
            "estimated_seconds": self.estimated_seconds,
            "estimated_hours": self.estimated_seconds / 3600,
            "time_budget_hours": self.time_budget_hours,
            "candidate_articles": self.candidate_articles,
            "duplicate_articles": self.duplicate_articles,
            "unselected_articles": self.unselected_articles,
            "uncovered_categories": list(self.uncovered_categories),
            "chunking": dict(self.chunking),
            "cost_model": self.cost_model.to_dict(),
            "cost_model_source": self.cost_model_source,
        }


class _WhitespaceTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element | None, name: str) -> str:
    if element is None:
        return ""
    for child in element:
        if _local_name(child.tag) == name:
            return child.text or ""
    return ""


def _iter_xml_pages(path: Path) -> Iterable[dict[str, str]]:
    opener = bz2.open if path.suffix == ".bz2" else Path.open
    if opener is bz2.open:
        stream = opener(path, "rt", encoding="utf-8")
    else:
        stream = opener(path, encoding="utf-8")
    with stream:
        for _, element in ET.iterparse(stream, events=("end",)):
            if _local_name(element.tag) != "page":
                continue
            revision = next(
                (child for child in element if _local_name(child.tag) == "revision"), None
            )
            yield {
                "id": _child_text(element, "id"),
                "title": _child_text(element, "title"),
                "text": _child_text(revision, "text"),
                "namespace": _child_text(element, "ns") or "0",
            }
            element.clear()


def _iter_jsonl_pages(path: Path) -> Iterable[dict[str, str]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, Mapping):
                raise ValueError(f"JSONL row at {path}:{line_number} is not an object")
            yield {
                "id": str(row.get("id") or row.get("title") or ""),
                "title": str(row.get("title", "")),
                "text": str(row.get("text", "")),
                "namespace": str(row.get("ns", row.get("namespace", "0"))),
            }


def _iter_pages(paths: Sequence[Path]) -> Iterable[dict[str, str]]:
    for path in paths:
        if path.suffix == ".jsonl":
            yield from _iter_jsonl_pages(path)
        elif path.suffix in {".bz2", ".xml"}:
            yield from _iter_xml_pages(path)
        else:
            raise CorpusPlanError(f"unsupported corpus source: {path}")


def chunk_count(token_count: int, size: int, overlap: int) -> int:
    """Return the number of GraphRAG token chunks for one article."""

    if token_count < 0 or size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("invalid token chunking parameters")
    if token_count == 0:
        return 0
    if token_count <= size:
        return 1
    step = size - overlap
    return 1 + (token_count - size + step - 1) // step


def _make_tokenizer(encoding_model: str) -> tuple[Any, str]:
    try:
        from graphrag.tokenizer.get_tokenizer import get_tokenizer
    except ImportError:
        return _WhitespaceTokenizer(), "whitespace-fallback"
    return get_tokenizer(encoding_model=encoding_model), f"graphrag:{encoding_model}"


def _scan_articles(
    paths: Sequence[Path],
    categories: Sequence[str],
    tokenizer: Any,
    *,
    chunk_size: int,
    overlap: int,
) -> tuple[list[CorpusArticle], int]:
    selected = {normalize_category(category).casefold() for category in categories}
    candidates: list[CorpusArticle] = []
    seen: set[str] = set()
    duplicates = 0
    order = 0
    for page in _iter_pages(paths):
        order += 1
        if page["namespace"] != "0":
            continue
        title = page["title"].strip()
        text = page["text"]
        if not title or not text:
            continue
        article_categories_found = article_categories(text)
        category_keys = {category.casefold() for category in article_categories_found}
        if selected and not selected.intersection(category_keys):
            continue
        article_id = page["id"] or title
        if article_id in seen:
            duplicates += 1
            continue
        seen.add(article_id)
        tokens = len(tokenizer.encode(text))
        candidates.append(CorpusArticle(
            id=article_id,
            title=title,
            categories=article_categories_found,
            tokens=tokens,
            chunks=chunk_count(tokens, chunk_size, overlap),
            order=order,
        ))
    return candidates, duplicates


def estimate_article_seconds(article: CorpusArticle, config: Any, model: CostModel) -> float:
    """Estimate one article's cost using the configured RAG parallelism."""

    parallel = max(1, int(getattr(config, "concurrent_requests", 1)))
    batch = max(1, int(getattr(config, "embedding_batch_size", 1)))
    gleanings = max(0, int(getattr(config, "max_gleanings", 0)))
    return (
        model.overhead_seconds_per_article
        + model.conversion_seconds_per_article
        + model.embedding_seconds_per_chunk * article.chunks / (batch * parallel)
        + model.extraction_seconds_per_token * article.tokens * (1 + gleanings) / parallel
        + model.community_seconds_per_chunk * article.chunks / parallel
    )


def corpus_plan_signature(
    config: Any,
    categories: Sequence[str],
    source_signature: Sequence[Mapping[str, Any]],
    cost_model: CostModel,
) -> str:
    payload = {
        "version": 1,
        "categories": list(categories),
        "source": list(source_signature),
        "articles": getattr(config, "articles", 0),
        "time_budget_hours": getattr(config, "rag_time_budget_hours", 24.0),
        "chunk_size": getattr(config, "chunk_size", 262144),
        "chunk_overlap": getattr(config, "chunk_overlap", DEFAULT_CHUNK_OVERLAP),
        "chunk_encoding_model": getattr(
            config, "chunk_encoding_model", DEFAULT_CHUNK_ENCODING_MODEL
        ),
        "embedding_batch_size": getattr(config, "embedding_batch_size", 4),
        "max_gleanings": getattr(config, "max_gleanings", 0),
        "method": getattr(config, "method", "standard"),
        "concurrent_requests": getattr(config, "concurrent_requests", 2),
        "cost_model": cost_model.to_dict(),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def load_cost_model(workspace: Path) -> tuple[CostModel, str]:
    """Load measured rates from a workspace profile, or use explicit defaults."""

    path = Path(workspace) / "cost_profile.json"
    if not path.exists():
        return DEFAULT_COST_MODEL, "built-in-estimate"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CostModel.from_dict(payload), str(path)
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        raise CorpusPlanError(f"could not read RAG cost profile {path}: {exc}") from exc


def _select_articles(
    candidates: Sequence[CorpusArticle],
    categories: Sequence[str],
    config: Any,
    model: CostModel,
) -> tuple[list[CorpusArticle], float]:
    budget_hours = float(getattr(config, "rag_time_budget_hours", 24.0))
    budget = math.inf if budget_hours == 0 else budget_hours * 3600
    max_articles = int(getattr(config, "articles", 0))
    priorities = {normalize_category(category).casefold(): index for index, category in enumerate(categories)}
    decorated = []
    for article in candidates:
        matched = [category.casefold() for category in article.categories if category.casefold() in priorities]
        priority = min((priorities[category] for category in matched), default=len(priorities))
        decorated.append((priority, article.order, article))
    decorated.sort(key=lambda item: (item[0], item[1]))
    selected: list[CorpusArticle] = []
    selected_ids: set[str] = set()
    covered: set[str] = set()
    used = 0.0

    def add(article: CorpusArticle) -> bool:
        nonlocal used
        if article.id in selected_ids:
            return False
        if max_articles and len(selected) >= max_articles:
            return False
        cost = estimate_article_seconds(article, config, model)
        if used + cost > budget + 1e-9:
            return False
        selected.append(article)
        selected_ids.add(article.id)
        used += cost
        covered.update(
            category.casefold() for category in article.categories if category.casefold() in priorities
        )
        return True

    for category in categories:
        key = normalize_category(category).casefold()
        if key in covered:
            continue
        options = [
            item for item in decorated
            if key in {category.casefold() for category in item[2].categories}
        ]
        options.sort(key=lambda item: (estimate_article_seconds(item[2], config, model), item[1]))
        for _, _, article in options:
            if add(article):
                break
    for _, _, article in decorated:
        add(article)
    if not selected:
        cheapest = min(estimate_article_seconds(article, config, model) for article in candidates)
        raise CorpusPlanError(
            f"RAG time budget {budget_hours:g}h cannot fit any candidate article; "
            f"cheapest estimate is {cheapest:.3f}s"
        )
    return selected, used


def plan_corpus(
    paths: Sequence[Path],
    *,
    config: Any,
    categories: Sequence[str],
    output_path: Path,
    cost_model: CostModel | None = None,
    cost_model_source: str = "provided",
    tokenizer: Any | None = None,
    source_signature: Sequence[Mapping[str, Any]] = (),
) -> CorpusPlan:
    """Measure candidate articles and write a budgeted, deduplicated corpus plan."""

    if not paths:
        raise CorpusPlanError("no Wikipedia dump files were selected")
    if cost_model is None:
        model = DEFAULT_COST_MODEL
        if cost_model_source == "provided":
            cost_model_source = "built-in-estimate"
    else:
        model = cost_model
    model.validate()
    chunk_size = int(getattr(config, "chunk_size", 262144))
    overlap = int(getattr(config, "chunk_overlap", DEFAULT_CHUNK_OVERLAP))
    encoding_model = getattr(config, "chunk_encoding_model", DEFAULT_CHUNK_ENCODING_MODEL)
    if tokenizer is None:
        tokenizer, tokenizer_source = _make_tokenizer(encoding_model)
    else:
        tokenizer_source = "provided"
    try:
        candidates, duplicates = _scan_articles(
            [Path(path) for path in paths],
            categories,
            tokenizer,
            chunk_size=chunk_size,
            overlap=overlap,
        )
    except CorpusPlanError:
        raise
    except (OSError, ET.ParseError, UnicodeError, ValueError, TypeError) as exc:
        raise CorpusPlanError(f"could not measure Wikipedia corpus: {exc}") from exc
    if not candidates:
        raise CorpusPlanError("the selected Wikipedia dump contains no main-namespace articles")
    selected, estimated_seconds = _select_articles(candidates, categories, config, model)
    selected_categories = tuple(normalize_category(category) for category in categories)
    covered = {
        category.casefold()
        for article in selected
        for category in article.categories
    }
    uncovered = tuple(
        category for category in selected_categories if category.casefold() not in covered
    )
    signature = corpus_plan_signature(config, selected_categories, source_signature, model)
    plan = CorpusPlan(
        article_ids=tuple(article.id for article in selected),
        categories=selected_categories,
        articles=len(selected),
        tokens=sum(article.tokens for article in selected),
        chunks=sum(article.chunks for article in selected),
        estimated_seconds=estimated_seconds,
        candidate_articles=len(candidates),
        duplicate_articles=duplicates,
        unselected_articles=len(candidates) - len(selected),
        uncovered_categories=uncovered,
        chunking={
            "type": "tokens",
            "size": chunk_size,
            "overlap": overlap,
            "encoding_model": encoding_model,
            "tokenizer": tokenizer_source,
        },
        cost_model=model,
        cost_model_source=cost_model_source,
        signature=signature,
        time_budget_hours=float(getattr(config, "rag_time_budget_hours", 24.0)),
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.write_text(json.dumps(plan.as_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return plan
