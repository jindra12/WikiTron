"""Wikipedia download and Microsoft GraphRAG initialization."""

from __future__ import annotations

import bz2
import json
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from .config import RagConfig
from .corpus_planner import (
    CorpusPlanError,
    corpus_plan_signature,
    load_cost_model,
    plan_corpus,
)
from .env import read_env_file, write_env_value
from .rag_categories import (
    category_matches,
    normalize_category,
    parse_categories,
    select_categories,
)
from .resources import run_command

DUMP_ROOT = "https://dumps.wikimedia.org/enwiki/latest/"
BUNDLE_SHARDS = {"small": 1, "medium": 2, "large": 5}
CONVERSION_FORMAT_VERSION = 3
GRAPHRAG_CONCURRENT_REQUESTS = 2
_SHARD_NAME = re.compile(
    r"enwiki-latest-pages-articles-multistream(?P<number>\d+)\.xml-p\d+p\d+\.bz2$"
)


class RagError(RuntimeError):
    """A Wikipedia bundle or GraphRAG workspace could not be prepared."""


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element | None, name: str) -> str:
    if element is None:
        return ""
    for child in element:
        if _local_name(child.tag) == name:
            return child.text or ""
    return ""


def discover_shards() -> list[str]:
    """Return the current English Wikipedia article shards in page-ID order."""

    request = Request(DUMP_ROOT, headers={"User-Agent": "WikiTron/1.0"})
    try:
        with urlopen(request, timeout=60) as response:
            listing = response.read().decode("utf-8", errors="replace")
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RagError(f"could not read the Wikimedia dump index: {exc}") from exc
    shards: list[tuple[int, str]] = []
    for href in re.findall(r'href=["\']([^"\']+)["\']', listing):
        name = Path(urlparse(href).path).name
        match = _SHARD_NAME.fullmatch(name)
        if match:
            shards.append((int(match.group("number")), urljoin(DUMP_ROOT, href)))
    shards.sort(key=lambda item: item[0])
    if not shards:
        raise RagError("no Wikipedia article shards were found in the Wikimedia index")
    return [url for _, url in shards]


def download_file(url: str, destination: Path) -> bool:
    """Download one file atomically; return False when it already exists."""

    if destination.exists() and destination.stat().st_size > 0:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = Request(url, headers={"User-Agent": "WikiTron/1.0"})
    try:
        with urlopen(request, timeout=120) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        os.replace(partial, destination)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        partial.unlink(missing_ok=True)
        raise RagError(f"could not download {url}: {exc}") from exc
    return True


def _source_name(url: str) -> str:
    name = Path(urlparse(url).path).name
    if not name:
        raise RagError(f"dump URL has no filename: {url}")
    return name


def _load_sources(workspace: Path, config: RagConfig, force: bool) -> dict:
    source_path = workspace / "source.json"
    if source_path.exists() and not force:
        try:
            saved = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RagError(f"invalid source manifest: {source_path}") from exc
        if saved.get("size") == config.size and saved.get("dump_url") == config.dump_url:
            return saved
    if config.dump_url:
        urls = [config.dump_url]
    else:
        urls = discover_shards()[: BUNDLE_SHARDS[config.size]]
    saved = {"size": config.size, "dump_url": config.dump_url, "urls": urls}
    source_path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    return saved


def _source_signature(paths: list[Path], urls: list[str]) -> list[dict]:
    return [
        {"url": url, "name": path.name, "size": path.stat().st_size}
        for path, url in zip(paths, urls, strict=True)
    ]


def resolve_categories(
    config: RagConfig,
    *,
    validator_client: Any | None = None,
    category_database: str | Path | None = None,
    category_model: str = "tested model",
) -> tuple[str, ...]:
    """Resolve auto/all/explicit category settings before converting the dump."""

    try:
        if config.category.strip().casefold() in {"all", "none"}:
            return ()
        if config.category.strip().casefold() != "auto":
            return parse_categories(config.category)
        if validator_client is None:
            # Direct offline callers can still prepare an unfiltered bundle.
            return ()
        database = category_database or Path(__file__).resolve().parent.parent / "data/capabilities.sqlite3"
        return select_categories(
            validator_client,
            config.category_count,
            database,
            model_name=category_model,
            rag_config=config,
        )
    except ValueError as exc:
        raise RagError(f"could not select Wikipedia categories: {exc}") from exc


def convert_dump(
    paths: list[Path],
    output_path: Path,
    max_articles: int = 0,
    categories: Sequence[str] = (),
    article_ids: Sequence[str] | None = None,
) -> int:
    """Convert Wikimedia page XML into GraphRAG's JSONL document format."""

    if not paths:
        raise RagError("no Wikipedia dump files were selected")
    selected = tuple(normalize_category(category) for category in categories)
    selected_ids = None if article_ids is None else {str(item) for item in article_ids}
    written_ids: set[str] = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_name(output_path.name + ".part")
    count = 0
    try:
        with partial.open("w", encoding="utf-8") as output:
            def write_row(article_id: str, title: str, text: str) -> None:
                nonlocal count
                if not title or not text or not category_matches(text, selected):
                    return
                if selected_ids is not None and (
                    article_id not in selected_ids or article_id in written_ids
                ):
                    return
                row = {"id": article_id, "title": title, "text": text}
                output.write(json.dumps(row, ensure_ascii=True) + "\n")
                if selected_ids is not None:
                    written_ids.add(article_id)
                count += 1

            for path in paths:
                if path.suffix == ".jsonl":
                    with path.open(encoding="utf-8") as stream:
                        for line_number, line in enumerate(stream, 1):
                            if not line.strip():
                                continue
                            try:
                                row = json.loads(line)
                            except json.JSONDecodeError as exc:
                                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
                            if not isinstance(row, dict):
                                raise ValueError(
                                    f"JSONL row at {path}:{line_number} is not an object"
                                )
                            title = str(row.get("title", ""))
                            text = str(row.get("text", ""))
                            write_row(str(row.get("id") or title), title, text)
                            if max_articles and count >= max_articles:
                                break
                else:
                    if path.suffix == ".bz2":
                        stream = bz2.open(path, "rt", encoding="utf-8")
                    else:
                        stream = path.open(encoding="utf-8")
                    with stream:
                        for _, element in ET.iterparse(stream, events=("end",)):
                            if _local_name(element.tag) != "page":
                                continue
                            title = _child_text(element, "title")
                            page_id = _child_text(element, "id")
                            revision = next(
                                (child for child in element if _local_name(child.tag) == "revision"),
                                None,
                            )
                            text = _child_text(revision, "text")
                            write_row(page_id or title, title, text)
                            element.clear()
                            if max_articles and count >= max_articles:
                                break
                if max_articles and count >= max_articles:
                    break
    except (OSError, ET.ParseError, UnicodeError, ValueError) as exc:
        partial.unlink(missing_ok=True)
        raise RagError(f"could not convert Wikipedia dump: {exc}") from exc
    if not count:
        partial.unlink(missing_ok=True)
        raise RagError("the selected Wikipedia dump contains no articles")
    os.replace(partial, output_path)
    return count


def _section_bounds(lines: list[str], section: str) -> tuple[int, int]:
    try:
        start = lines.index(f"{section}:")
    except ValueError as exc:
        raise RagError(f"GraphRAG settings have no {section} section") from exc
    end = len(lines)
    for index in range(start + 1, len(lines)):
        line = lines[index]
        if line and not line[0].isspace() and line.endswith(":"):
            end = index
            break
    return start, end


def _set_input_settings(lines: list[str]) -> None:
    start, end = _section_bounds(lines, "input")
    values = {"type": "jsonl", "id_column": "id", "title_column": "title", "text_column": "text"}
    type_index = next(
        (index for index in range(start + 1, end) if lines[index].startswith("  type:")),
        None,
    )
    for key, value in values.items():
        index = next(
            (index for index in range(start + 1, end) if lines[index].startswith(f"  {key}:")),
            None,
        )
        if index is not None:
            lines[index] = f"  {key}: {value}"
    missing = [f"  {key}: {value}" for key, value in values.items() if not any(
        line.startswith(f"  {key}:") for line in lines[start + 1 : end]
    )]
    if missing:
        insert_at = (type_index + 1) if type_index is not None else start + 1
        lines[insert_at:insert_at] = missing


def _set_concurrent_requests(
    lines: list[str], concurrent_requests: int = GRAPHRAG_CONCURRENT_REQUESTS
) -> None:
    for index, line in enumerate(lines):
        if line.startswith("concurrent_requests:"):
            lines[index] = f"concurrent_requests: {concurrent_requests}"
            return
    insert_at = next(
        (
            index
            for index, line in enumerate(lines)
            if line and not line[0].isspace() and not line.startswith("#") and line.endswith(":")
        ),
        len(lines),
    )
    lines.insert(insert_at, f"concurrent_requests: {concurrent_requests}")


def _set_chunking_setting(lines: list[str], key: str, value: object) -> None:
    try:
        start, end = _section_bounds(lines, "chunking")
    except (ValueError, RagError):
        lines.extend(["chunking:", f"  {key}: {value}"])
        return
    index = next(
        (index for index in range(start, end) if lines[index].startswith(f"  {key}:")),
        None,
    )
    if index is None:
        lines.insert(start + 1, f"  {key}: {value}")
    else:
        lines[index] = f"  {key}: {value}"


def _set_chunking_size(lines: list[str], chunk_size: int) -> None:
    _set_chunking_setting(lines, "size", chunk_size)


def _set_workflow_setting(lines: list[str], section: str, key: str, value: int) -> None:
    try:
        start, end = _section_bounds(lines, section)
    except RagError:
        lines.extend([f"{section}:", f"  {key}: {value}"])
        return
    index = next(
        (index for index in range(start + 1, end) if lines[index].startswith(f"  {key}:")),
        None,
    )
    if index is None:
        lines.insert(start + 1, f"  {key}: {value}")
    else:
        lines[index] = f"  {key}: {value}"


def _set_model_settings(lines: list[str], section: str, model: str, api_base: str) -> None:
    start, end = _section_bounds(lines, section)
    model_id = next(
        (index for index in range(start + 1, end) if re.match(r"^  \S.*:$", lines[index])),
        None,
    )
    if model_id is None:
        raise RagError(f"GraphRAG settings have no model in {section}")
    model_index = next(
        (index for index in range(model_id + 1, end) if lines[index].startswith("    model:")),
        None,
    )
    if model_index is None:
        raise RagError(f"GraphRAG settings have no model name in {section}")
    lines[model_index] = f"    model: {model}"
    if not api_base:
        api_index = next(
            (index for index in range(model_index + 1, end) if lines[index].startswith("    api_base:")),
            None,
        )
        if api_index is not None:
            del lines[api_index]
        return
    api_index = next(
        (index for index in range(model_index + 1, end) if lines[index].startswith("    api_base:")),
        None,
    )
    if api_index is not None:
        lines[api_index] = f"    api_base: {api_base}"
    else:
        lines.insert(model_index + 1, f"    api_base: {api_base}")


def configure_settings(path: Path, config: RagConfig) -> None:
    """Apply WikiTron's JSONL input and model settings to GraphRAG YAML."""

    lines = path.read_text(encoding="utf-8").splitlines()
    _set_input_settings(lines)
    _set_concurrent_requests(lines, config.concurrent_requests)
    _set_chunking_size(lines, config.chunk_size)
    _set_chunking_setting(lines, "overlap", config.chunk_overlap)
    _set_chunking_setting(lines, "encoding_model", config.chunk_encoding_model)
    _set_workflow_setting(lines, "embed_text", "batch_size", config.embedding_batch_size)
    _set_workflow_setting(lines, "extract_graph", "max_gleanings", config.max_gleanings)
    _set_workflow_setting(lines, "extract_claims", "max_gleanings", config.max_gleanings)
    _set_model_settings(lines, "completion_models", config.model, config.api_base)
    _set_model_settings(lines, "embedding_models", config.embedding_model, config.api_base)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_graphrag(workspace: Path, config: RagConfig, command: str) -> None:
    if config.api_key_env:
        api_key = os.environ.get(config.api_key_env, "")
        if not api_key:
            api_key = read_env_file(Path(__file__).resolve().parent.parent / ".env").get(
                config.api_key_env, ""
            )
        if api_key:
            os.environ["GRAPHRAG_API_KEY"] = api_key
            write_env_value(workspace / ".env", "GRAPHRAG_API_KEY", api_key)
    arguments = [sys.executable, "-m", "wikitron.graphrag_compat", command, "--root", str(workspace)]
    if command == "init":
        arguments.extend(["--model", config.model, "--embedding", config.embedding_model])
    else:
        arguments.extend(["--method", config.method])
    run_command(
        arguments,
        timeout_seconds=config.timeout_seconds,
        cwd=str(workspace),
        env=os.environ.copy(),
    )


def _index_marker_matches(
    marker: Path,
    signature: list[dict],
    config: RagConfig,
    articles: int,
    categories: Sequence[str] = (),
    plan_signature: str = "",
) -> bool:
    if not marker.exists():
        return False
    try:
        saved = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        saved.get("signature") == signature
        and saved.get("method") == config.method
        and saved.get("model") == config.model
        and saved.get("embedding_model") == config.embedding_model
        and saved.get("api_base") == config.api_base
        and saved.get("articles") == articles
        and saved.get("category") == config.category
        and saved.get("categories") == list(categories)
        and saved.get("chunk_size") == config.chunk_size
        and saved.get("chunk_overlap") == config.chunk_overlap
        and saved.get("chunk_encoding_model") == config.chunk_encoding_model
        and saved.get("embedding_batch_size") == config.embedding_batch_size
        and saved.get("max_gleanings") == config.max_gleanings
        and saved.get("plan_signature", "") == plan_signature
    )


def _workspace_path(config: RagConfig) -> Path:
    root = Path(config.root)
    if not root.is_absolute():
        root = Path(__file__).resolve().parent.parent / root
    return root / config.size


def initialize_rag(
    config: RagConfig,
    *,
    force: bool = False,
    skip_download: bool = False,
    skip_index: bool = False,
    validator_client: Any | None = None,
    category_database: str | Path | None = None,
    category_model: str = "tested model",
) -> dict:
    """Download, plan, convert, and index a selected Wikipedia bundle."""

    config.validate()
    categories = resolve_categories(
        config,
        validator_client=validator_client,
        category_database=category_database,
        category_model=category_model,
    )
    workspace = _workspace_path(config)
    workspace.mkdir(parents=True, exist_ok=True)
    source = _load_sources(workspace, config, force)
    urls = source["urls"]
    if not urls:
        raise RagError("the source manifest contains no dump files")
    paths = [workspace / "downloads" / _source_name(url) for url in urls]
    downloaded = 0
    for url, path in zip(urls, paths, strict=True):
        if skip_download:
            if not path.exists() or path.stat().st_size == 0:
                raise RagError(f"download is missing: {path}")
        elif download_file(url, path):
            downloaded += 1
    signature = _source_signature(paths, urls)
    input_path = workspace / "input" / "wikipedia.jsonl"
    conversion_marker = workspace / "conversion.json"
    plan_path = workspace / "corpus_plan.json"
    planning = validator_client is not None and config.rag_time_budget_hours > 0
    plan_signature = ""
    cost_model = None
    cost_model_source = ""
    if planning:
        try:
            cost_model, cost_model_source = load_cost_model(workspace)
            plan_signature = corpus_plan_signature(config, categories, signature, cost_model)
        except CorpusPlanError as exc:
            raise RagError(str(exc)) from exc
    converted = False
    articles = 0
    plan_payload = None
    if not force and input_path.exists() and conversion_marker.exists():
        try:
            saved = json.loads(conversion_marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RagError(f"invalid conversion manifest: {conversion_marker}") from exc
        if (
            saved.get("signature") == signature
            and saved.get("max_articles") == config.articles
            and saved.get("category") == config.category
            and saved.get("category_count") == config.category_count
            and saved.get("categories") == list(categories)
            and saved.get("version") == CONVERSION_FORMAT_VERSION
            and saved.get("chunk_overlap") == config.chunk_overlap
            and saved.get("chunk_encoding_model") == config.chunk_encoding_model
            and saved.get("plan_signature", "") == plan_signature
        ):
            articles = saved.get("articles", 0)
            if planning:
                if not plan_path.exists():
                    converted = True
                else:
                    try:
                        plan_payload = json.loads(plan_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        raise RagError(f"invalid corpus plan: {plan_path}") from exc
                    if not isinstance(plan_payload, dict) or plan_payload.get("signature") != plan_signature:
                        converted = True
        else:
            converted = True
    else:
        converted = True
    if converted:
        marker_payload = {
            "version": CONVERSION_FORMAT_VERSION,
            "signature": signature,
            "max_articles": config.articles,
            "category": config.category,
            "category_count": config.category_count,
            "categories": list(categories),
            "chunk_overlap": config.chunk_overlap,
            "chunk_encoding_model": config.chunk_encoding_model,
            "plan_signature": plan_signature,
        }
        if planning:
            try:
                plan = plan_corpus(
                    paths,
                    config=config,
                    categories=categories,
                    output_path=plan_path,
                    cost_model=cost_model,
                    cost_model_source=cost_model_source,
                    source_signature=signature,
                )
            except CorpusPlanError as exc:
                raise RagError(str(exc)) from exc
            plan_payload = plan.as_dict()
            articles = convert_dump(
                paths,
                input_path,
                categories=categories,
                article_ids=plan.article_ids,
            )
            marker_payload["corpus_plan"] = plan_payload
        else:
            articles = convert_dump(paths, input_path, config.articles, categories)
        marker_payload["articles"] = articles
        conversion_marker.write_text(
            json.dumps(marker_payload, indent=2) + "\n", encoding="utf-8"
        )
    if skip_index:
        return {
            "workspace": workspace,
            "articles": articles,
            "downloaded": downloaded,
            "converted": converted,
            "indexed": False,
            "category": config.category,
            "categories": list(categories),
            "corpus_plan": plan_payload,
        }
    settings_path = workspace / "settings.yaml"
    if not settings_path.exists():
        _run_graphrag(workspace, config, "init")
    configure_settings(settings_path, config)
    marker = workspace / "index.json"
    output_dir = workspace / "output"
    if not force and _index_marker_matches(
        marker, signature, config, articles, categories, plan_signature
    ) and output_dir.exists() and any(output_dir.iterdir()):
        indexed = False
    else:
        _run_graphrag(workspace, config, "index")
        marker.write_text(
            json.dumps(
                {
                    "signature": signature,
                    "method": config.method,
                    "model": config.model,
                    "embedding_model": config.embedding_model,
                    "api_base": config.api_base,
                    "articles": articles,
                    "category": config.category,
                    "categories": list(categories),
                    "chunk_size": config.chunk_size,
                    "chunk_overlap": config.chunk_overlap,
                    "chunk_encoding_model": config.chunk_encoding_model,
                    "embedding_batch_size": config.embedding_batch_size,
                    "max_gleanings": config.max_gleanings,
                    "plan_signature": plan_signature,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        indexed = True
    return {
        "workspace": workspace,
        "articles": articles,
        "downloaded": downloaded,
        "converted": converted,
        "indexed": indexed,
        "category": config.category,
        "categories": list(categories),
        "corpus_plan": plan_payload,
    }
