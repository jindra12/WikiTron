#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYENV_ROOT="$ROOT/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"

RAG_SIZE="small"
RAG_ARTICLES=""
SKIP_RAG=0
SKIP_INDEX=0
SKIP_DOWNLOAD=0

usage() {
  cat <<'EOF'
Usage: ./install.sh [options]

Options:
  --rag-size small|medium|large  Wikipedia bundle preset (default: small)
  --rag-articles N               Maximum articles; 0 means all selected articles
  --skip-rag                     Install Python/GraphRAG without initializing RAG
  --skip-index                   Download and convert Wikipedia without indexing
  --skip-download                Reuse files already in the RAG workspace
  -h, --help                     Show this help

GraphRAG indexing requires GRAPHRAG_API_KEY (or an api_base configured in rag/<size>/settings.yaml).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rag-size)
      [[ $# -ge 2 ]] || { echo "--rag-size requires a value" >&2; exit 2; }
      RAG_SIZE="$2"
      shift 2
      ;;
    --rag-articles)
      [[ $# -ge 2 ]] || { echo "--rag-articles requires a value" >&2; exit 2; }
      RAG_ARTICLES="$2"
      shift 2
      ;;
    --skip-rag) SKIP_RAG=1; shift ;;
    --skip-index) SKIP_INDEX=1; shift ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$RAG_SIZE" in
  small|medium|large) ;;
  *) echo "invalid --rag-size: $RAG_SIZE" >&2; exit 2 ;;
esac
if [[ -n "$RAG_ARTICLES" && ! "$RAG_ARTICLES" =~ ^[0-9]+$ ]]; then
  echo "--rag-articles must be a non-negative integer" >&2
  exit 2
fi
if ! command -v pyenv >/dev/null 2>&1; then
  echo "pyenv and pyenv-virtualenv are required; see README.md" >&2
  exit 1
fi

cd "$ROOT"
git submodule update --init --recursive
pyenv install -s 3.12.12
if ! pyenv versions --bare | grep -qx wikitron; then
  pyenv virtualenv 3.12.12 wikitron
fi
pyenv local wikitron
pyenv exec python -m pip install -e vendor/graphrag/packages/graphrag
pyenv exec python -m pip install -e .

if [[ "$SKIP_RAG" -eq 0 ]]; then
  args=(init-rag --size "$RAG_SIZE")
  [[ -z "$RAG_ARTICLES" ]] || args+=(--articles "$RAG_ARTICLES")
  [[ "$SKIP_INDEX" -eq 0 ]] || args+=(--skip-index)
  [[ "$SKIP_DOWNLOAD" -eq 0 ]] || args+=(--skip-download)
  pyenv exec python -m wikitron "${args[@]}"
fi
