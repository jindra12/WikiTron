"""Standalone installer for the exact Wikipedia RAG bundle in a published package."""

from __future__ import annotations

import argparse
import bz2
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

GRAPHRAG_CONCURRENT_REQUESTS = 2
GRAPHRAG_CHUNK_SIZE = 262144
GRAPHRAG_CHUNK_OVERLAP = 100
GRAPHRAG_CHUNK_ENCODING_MODEL = "o200k_base"
GRAPHRAG_EMBEDDING_BATCH_SIZE = 4
GRAPHRAG_MAX_GLEANINGS = 0
_CATEGORY_LINK = re.compile(
    r"\[\[\s*Category\s*:\s*(?P<name>[^\[\]|#]+?)(?:#[^\[\]|]*)?(?:\|[^\[\]]*)?\]\]",
    re.IGNORECASE,
)


def _chunk_size(value: str) -> int:
    try:
        number = int(value[:-1]) * 1024 if value.lower().endswith("k") else int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("chunk size must be an integer or K-suffixed value") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("chunk size must be positive")
    return number


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element | None, name: str) -> str:
    if element is None:
        return ""
    for child in element:
        if _local_name(child.tag) == name:
            return child.text or ""
    return ""


def _normalize_category(value: str) -> str:
    category = re.sub(r"^\s*Category\s*:\s*", "", value.strip(), flags=re.IGNORECASE)
    category = re.sub(r"\s+", " ", category.replace("_", " ")).strip()
    if not category or any(character in category for character in "[]|"):
        raise ValueError(f"invalid Wikipedia category: {value!r}")
    return category


def _parse_categories(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        if value.strip().casefold() in {"", "all", "none", "auto"}:
            return ()
        raw_categories = value.split(",")
    else:
        raw_categories = value
    categories: list[str] = []
    seen: set[str] = set()
    for raw in raw_categories:
        category = _normalize_category(str(raw))
        if category.casefold() not in seen:
            categories.append(category)
            seen.add(category.casefold())
    return tuple(categories)


def _category_matches(text: str, categories: Sequence[str]) -> bool:
    if not categories:
        return True
    selected = {_normalize_category(category).casefold() for category in categories}
    for match in _CATEGORY_LINK.finditer(text):
        if _normalize_category(match.group("name")).casefold() in selected:
            return True
    return False


def convert_dump(
    paths: list[Path],
    output_path: Path,
    max_articles: int = 0,
    categories: Sequence[str] = (),
    article_ids: Sequence[str] | None = None,
) -> int:
    """Convert Wikimedia XML bz2 files to GraphRAG JSONL without WikiTron installed."""

    if not paths:
        raise RuntimeError("no Wikipedia dump files were selected")
    selected = tuple(_normalize_category(category) for category in categories)
    selected_ids = None if article_ids is None else {str(item) for item in article_ids}
    written_ids: set[str] = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_name(output_path.name + ".part")
    count = 0
    try:
        with partial.open("w", encoding="utf-8") as output:
            for path in paths:
                with bz2.open(path, "rt", encoding="utf-8") as stream:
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
                        article_id = page_id or title
                        if (
                            title
                            and text
                            and (
                                selected_ids is None
                                or (article_id in selected_ids and article_id not in written_ids)
                            )
                            and _category_matches(text, selected)
                        ):
                            row = {"id": article_id, "title": title, "text": text}
                            output.write(json.dumps(row, ensure_ascii=True) + "\n")
                            if selected_ids is not None:
                                written_ids.add(article_id)
                            count += 1
                        element.clear()
                        if max_articles and count >= max_articles:
                            break
                if max_articles and count >= max_articles:
                    break
    except (OSError, ET.ParseError, UnicodeError, ValueError) as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"could not convert Wikipedia dump: {exc}") from exc
    if not count:
        partial.unlink(missing_ok=True)
        raise RuntimeError("the selected Wikipedia dump contains no articles")
    partial.replace(output_path)
    return count


def _normalize_jsonl(
    source: Path,
    destination: Path,
    categories: Sequence[str] = (),
    article_ids: Sequence[str] | None = None,
) -> int:
    """Copy JSONL with ASCII escapes so GraphRAG does not split Unicode separators."""

    selected = tuple(_normalize_category(category) for category in categories)
    selected_ids = None if article_ids is None else {str(item) for item in article_ids}
    written_ids: set[str] = set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    count = 0
    try:
        with source.open(encoding="utf-8") as input_file, partial.open("w", encoding="utf-8") as output:
            for line_number, line in enumerate(input_file, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSONL at {source}:{line_number}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"JSONL row is not an object at {source}:{line_number}")
                article_id = str(row.get("id") or row.get("title") or "")
                if not _category_matches(str(row.get("text", "")), selected):
                    continue
                if selected_ids is not None and (
                    article_id not in selected_ids or article_id in written_ids
                ):
                    continue
                output.write(json.dumps(row, ensure_ascii=True) + "\n")
                if selected_ids is not None:
                    written_ids.add(article_id)
                count += 1
    except (OSError, UnicodeError, ValueError) as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"could not normalize JSONL input: {exc}") from exc
    if not count:
        partial.unlink(missing_ok=True)
        raise RuntimeError("the included JSONL file contains no documents")
    partial.replace(destination)
    return count


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = Request(url, headers={"User-Agent": "WikiTron-RAG-installer/1.0"})
    try:
        with urlopen(request, timeout=120) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        partial.replace(destination)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"could not download {url}: {exc}") from exc


def _section_bounds(lines: list[str], section: str) -> tuple[int, int]:
    try:
        start = lines.index(f"{section}:")
    except ValueError as exc:
        raise RuntimeError(f"GraphRAG settings have no {section} section") from exc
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
    missing = [
        f"  {key}: {value}"
        for key, value in values.items()
        if not any(line.startswith(f"  {key}:") for line in lines[start + 1 : end])
    ]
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
    except RuntimeError:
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
    except RuntimeError:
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
        raise RuntimeError(f"GraphRAG settings have no model in {section}")
    model_index = next(
        (index for index in range(model_id + 1, end) if lines[index].startswith("    model:")),
        None,
    )
    if model_index is None:
        raise RuntimeError(f"GraphRAG settings have no model name in {section}")
    lines[model_index] = f"    model: {model}"
    api_index = next(
        (index for index in range(model_index + 1, end) if lines[index].startswith("    api_base:")),
        None,
    )
    if not api_base:
        if api_index is not None:
            del lines[api_index]
        return
    if api_index is not None:
        lines[api_index] = f"    api_base: {api_base}"
    else:
        lines.insert(model_index + 1, f"    api_base: {api_base}")


def configure_settings(path: Path, config: dict) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    _set_input_settings(lines)
    _set_concurrent_requests(
        lines, config.get("concurrent_requests", GRAPHRAG_CONCURRENT_REQUESTS)
    )
    _set_chunking_size(lines, config.get("chunk_size", GRAPHRAG_CHUNK_SIZE))
    _set_chunking_setting(lines, "overlap", config.get("chunk_overlap", GRAPHRAG_CHUNK_OVERLAP))
    _set_chunking_setting(
        lines, "encoding_model", config.get("chunk_encoding_model", GRAPHRAG_CHUNK_ENCODING_MODEL)
    )
    _set_workflow_setting(
        lines, "embed_text", "batch_size", config.get("embedding_batch_size", GRAPHRAG_EMBEDDING_BATCH_SIZE)
    )
    _set_workflow_setting(
        lines, "extract_graph", "max_gleanings", config.get("max_gleanings", GRAPHRAG_MAX_GLEANINGS)
    )
    _set_workflow_setting(
        lines, "extract_claims", "max_gleanings", config.get("max_gleanings", GRAPHRAG_MAX_GLEANINGS)
    )
    _set_model_settings(lines, "completion_models", config["model"], config.get("api_base", ""))
    _set_model_settings(
        lines, "embedding_models", config["embedding_model"], config.get("api_base", "")
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_graphrag(workspace: Path, config: dict, command: str) -> None:
    compatibility = Path(__file__).with_name("graphrag_compat.py")
    if compatibility.exists():
        arguments = [sys.executable, str(compatibility), command, "--root", str(workspace)]
    else:
        arguments = [sys.executable, "-m", "graphrag", command, "--root", str(workspace)]
    if command == "init":
        arguments.extend(["--model", config["model"], "--embedding", config["embedding_model"]])
    else:
        arguments.extend(["--method", config["method"]])
    subprocess.run(arguments, check=True, cwd=workspace)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", help="directory for the rebuilt GraphRAG workspace")
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--concurrent-requests", type=int)
    parser.add_argument("--chunk-size", type=_chunk_size)
    parser.add_argument("--category", help="category, comma-separated categories, all, or auto")
    parser.add_argument(
        "--category-count", "--categories", dest="category_count", type=int,
        help="saved automatic category count",
    )
    parser.add_argument("--embedding-batch-size", type=int)
    parser.add_argument("--max-gleanings", type=int)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    if args.concurrent_requests is not None:
        if args.concurrent_requests <= 0:
            parser.error("--concurrent-requests must be a positive integer")
        config["concurrent_requests"] = args.concurrent_requests
    if args.chunk_size is not None:
        if args.chunk_size <= 0:
            parser.error("--chunk-size must be a positive integer")
        config["chunk_size"] = args.chunk_size
    if args.category is not None:
        config["category"] = args.category
        if args.category.strip().casefold() != "auto" or "categories" not in config:
            config["categories"] = list(_parse_categories(args.category))
    if args.category_count is not None:
        if args.category_count <= 0:
            parser.error("--category-count must be a positive integer")
        config["category_count"] = args.category_count
    if args.embedding_batch_size is not None:
        if args.embedding_batch_size <= 0:
            parser.error("--embedding-batch-size must be a positive integer")
        config["embedding_batch_size"] = args.embedding_batch_size
    if args.max_gleanings is not None:
        if args.max_gleanings < 0:
            parser.error("--max-gleanings must be a non-negative integer")
        config["max_gleanings"] = args.max_gleanings
    categories = _parse_categories(config.get("categories", config.get("category", "all")))
    corpus_plan = manifest.get("corpus_plan") or {}
    article_ids = corpus_plan.get("article_ids") if isinstance(corpus_plan, dict) else None
    workspace = Path(args.workspace) if args.workspace else root / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    input_path = workspace / "input" / "wikipedia.jsonl"
    included = manifest.get("included_file")
    if included:
        source = root / included
        if not source.is_file():
            raise RuntimeError(f"included RAG file is missing: {source}")
        if source.name.endswith(".jsonl"):
            articles = _normalize_jsonl(source, input_path, categories, article_ids)
        elif source.name.endswith(".bz2"):
            articles = convert_dump(
                [source],
                input_path,
                0 if article_ids is not None else manifest.get("articles", 0),
                categories,
                article_ids,
            )
        else:
            raise RuntimeError("included RAG file must be .jsonl or .xml.bz2")
    else:
        urls = manifest["sources"]["urls"]
        if not urls:
            raise RuntimeError("RAG manifest contains no source URLs or included file")
        paths = []
        for url in urls:
            name = Path(urlparse(url).path).name
            if not name:
                raise RuntimeError(f"source URL has no filename: {url}")
            destination = workspace / "downloads" / name
            if not destination.exists() or destination.stat().st_size == 0:
                _download(url, destination)
            paths.append(destination)
        articles = convert_dump(
            paths,
            input_path,
            0 if article_ids is not None else manifest.get("articles", 0),
            categories,
            article_ids,
        )

    settings_path = workspace / "settings.yaml"
    packaged_settings = root / "settings.yaml"
    if packaged_settings.exists():
        shutil.copy2(packaged_settings, settings_path)
    elif not settings_path.exists():
        _run_graphrag(workspace, config, "init")
    configure_settings(settings_path, config)
    if not args.skip_index:
        _run_graphrag(workspace, config, "index")
    (workspace / "install.json").write_text(
        json.dumps({"manifest": manifest, "articles": articles}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wikipedia RAG workspace: {workspace}")
    print(f"articles: {articles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
