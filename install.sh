#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYENV_ROOT="$ROOT/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"

RAG_SIZE="small"
RAG_ARTICLES=""
RAG_TIME_BUDGET_HOURS=""
RAG_CONCURRENT_REQUESTS=""
RAG_CHUNK_SIZE=""
RAG_CHUNK_OVERLAP=""
RAG_CHUNK_ENCODING_MODEL=""
RAG_CATEGORY=""
RAG_CATEGORY_COUNT=""
RAG_EMBEDDING_BATCH_SIZE=""
RAG_MAX_GLEANINGS=""
SKIP_RAG=0
SKIP_INDEX=0
SKIP_DOWNLOAD=0
FORCE=0
SKIP_VALIDATOR=0
UPDATE_VALIDATOR=0
VALIDATOR_URL=""
VALIDATOR_API_KEY=""
VALIDATOR_API_KEY_FILE=""
VALIDATOR_MODEL=""
VALIDATOR_REASONING=""
VALIDATOR_REASONING_SET=0

usage() {
  cat <<'EOF'
Usage: ./install.sh [options]

Options:
  --rag-size small|medium|large  Wikipedia bundle preset (default: small)
  --rag-articles N               Maximum articles; 0 means all selected articles
  --rag-time-budget-hours N      RAG-only corpus planning budget (default: 24; 0 disables)
  --rag-concurrent-requests N    GraphRAG concurrent requests (default: 2)
  --rag-chunk-size N             GraphRAG chunk tokens; K suffix accepted (default: 256K)
  --rag-chunk-overlap N          GraphRAG chunk overlap tokens (default: 100)
  --rag-chunk-encoding-model ID  GraphRAG chunk tokenizer (default: o200k_base)
  --rag-category VALUE           Category, comma-separated categories, all, or auto (default: auto)
  --rag-category-count N         Validator-selected category count (default: 3)
  --rag-embedding-batch-size N   GraphRAG embedding batch size (default: 4)
  --rag-max-gleanings N          Maximum extraction gleanings; 0 disables them (default: 0)
  --skip-rag                     Install Python/GraphRAG without initializing RAG
  --skip-index                   Download and convert Wikipedia without indexing
  --skip-download                Reuse files already in the RAG workspace
  --force                        Continue after a validator connection failure
  --skip-validator               Skip validator setup and the Hello test
  --update-validator             Only update and test the validator connection
  --validator-url URL            Non-interactive validator chat URL
  --validator-api-key KEY        Non-interactive validator API key
  --validator-api-key-file FILE  Read the validator API key from a file
  --validator-model ID           Non-interactive validator model ID
  --validator-reasoning EFFORT   Non-interactive reasoning_effort value
  -h, --help                     Show this help

GraphRAG uses the validator OpenAI client by default; set [rag] use_validator = false for a separate endpoint.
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
    --rag-time-budget-hours)
      [[ $# -ge 2 ]] || { echo "--rag-time-budget-hours requires a value" >&2; exit 2; }
      RAG_TIME_BUDGET_HOURS="$2"
      shift 2
      ;;
    --rag-concurrent-requests)
      [[ $# -ge 2 ]] || { echo "--rag-concurrent-requests requires a value" >&2; exit 2; }
      RAG_CONCURRENT_REQUESTS="$2"
      shift 2
      ;;
    --rag-chunk-size)
      [[ $# -ge 2 ]] || { echo "--rag-chunk-size requires a value" >&2; exit 2; }
      RAG_CHUNK_SIZE="$2"
      shift 2
      ;;
    --rag-chunk-overlap)
      [[ $# -ge 2 ]] || { echo "--rag-chunk-overlap requires a value" >&2; exit 2; }
      RAG_CHUNK_OVERLAP="$2"
      shift 2
      ;;
    --rag-chunk-encoding-model)
      [[ $# -ge 2 ]] || { echo "--rag-chunk-encoding-model requires a value" >&2; exit 2; }
      RAG_CHUNK_ENCODING_MODEL="$2"
      shift 2
      ;;
    --rag-category)
      [[ $# -ge 2 ]] || { echo "--rag-category requires a value" >&2; exit 2; }
      RAG_CATEGORY="$2"
      shift 2
      ;;
    --rag-category-count)
      [[ $# -ge 2 ]] || { echo "--rag-category-count requires a value" >&2; exit 2; }
      RAG_CATEGORY_COUNT="$2"
      shift 2
      ;;
    --rag-embedding-batch-size)
      [[ $# -ge 2 ]] || { echo "--rag-embedding-batch-size requires a value" >&2; exit 2; }
      RAG_EMBEDDING_BATCH_SIZE="$2"
      shift 2
      ;;
    --rag-max-gleanings)
      [[ $# -ge 2 ]] || { echo "--rag-max-gleanings requires a value" >&2; exit 2; }
      RAG_MAX_GLEANINGS="$2"
      shift 2
      ;;
    --validator-url)
      [[ $# -ge 2 ]] || { echo "--validator-url requires a value" >&2; exit 2; }
      VALIDATOR_URL="$2"
      shift 2
      ;;
    --validator-api-key)
      [[ $# -ge 2 ]] || { echo "--validator-api-key requires a value" >&2; exit 2; }
      VALIDATOR_API_KEY="$2"
      shift 2
      ;;
    --validator-api-key-file)
      [[ $# -ge 2 ]] || { echo "--validator-api-key-file requires a value" >&2; exit 2; }
      VALIDATOR_API_KEY_FILE="$2"
      shift 2
      ;;
    --validator-model)
      [[ $# -ge 2 ]] || { echo "--validator-model requires a value" >&2; exit 2; }
      VALIDATOR_MODEL="$2"
      shift 2
      ;;
    --validator-reasoning)
      [[ $# -ge 2 ]] || { echo "--validator-reasoning requires a value" >&2; exit 2; }
      VALIDATOR_REASONING="$2"
      VALIDATOR_REASONING_SET=1
      shift 2
      ;;
    --force) FORCE=1; shift ;;
    --skip-validator) SKIP_VALIDATOR=1; shift ;;
    --update-validator) UPDATE_VALIDATOR=1; shift ;;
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
if [[ -n "$RAG_TIME_BUDGET_HOURS" && ! "$RAG_TIME_BUDGET_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "--rag-time-budget-hours must be a non-negative number" >&2
  exit 2
fi
if [[ -n "$RAG_CONCURRENT_REQUESTS" && ! "$RAG_CONCURRENT_REQUESTS" =~ ^[1-9][0-9]*$ ]]; then
  echo "--rag-concurrent-requests must be a positive integer" >&2
  exit 2
fi
if [[ -n "$RAG_CHUNK_SIZE" && ! "$RAG_CHUNK_SIZE" =~ ^[1-9][0-9]*[kK]?$ ]]; then
  echo "--rag-chunk-size must be a positive integer or K-suffixed value" >&2
  exit 2
fi
if [[ -n "$RAG_CHUNK_OVERLAP" && ! "$RAG_CHUNK_OVERLAP" =~ ^[0-9]+$ ]]; then
  echo "--rag-chunk-overlap must be a non-negative integer" >&2
  exit 2
fi
if [[ -n "$RAG_CATEGORY_COUNT" && ! "$RAG_CATEGORY_COUNT" =~ ^[1-9][0-9]*$ ]]; then
  echo "--rag-category-count must be a positive integer" >&2
  exit 2
fi
if [[ -n "$RAG_EMBEDDING_BATCH_SIZE" && ! "$RAG_EMBEDDING_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "--rag-embedding-batch-size must be a positive integer" >&2
  exit 2
fi
if [[ -n "$RAG_MAX_GLEANINGS" && ! "$RAG_MAX_GLEANINGS" =~ ^[0-9]+$ ]]; then
  echo "--rag-max-gleanings must be a non-negative integer" >&2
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

validator_args=()
[[ -z "$VALIDATOR_URL" ]] || validator_args+=(--url "$VALIDATOR_URL")
[[ -z "$VALIDATOR_API_KEY" ]] || validator_args+=(--api-key "$VALIDATOR_API_KEY")
[[ -z "$VALIDATOR_API_KEY_FILE" ]] || validator_args+=(--api-key-file "$VALIDATOR_API_KEY_FILE")
[[ -z "$VALIDATOR_MODEL" ]] || validator_args+=(--model "$VALIDATOR_MODEL")
if [[ "$VALIDATOR_REASONING_SET" -eq 1 ]]; then
  validator_args+=(--reasoning-effort "$VALIDATOR_REASONING")
fi
if [[ ${#validator_args[@]} -gt 0 ]]; then
  validator_args+=(--non-interactive)
fi

run_validator() {
  if [[ "$SKIP_VALIDATOR" -eq 1 ]]; then
    return 0
  fi
  if pyenv exec python scripts/validate-validator.py "${validator_args[@]}"; then
    return 0
  fi
  if [[ "$FORCE" -eq 1 ]]; then
    echo "Validator connection failed; continuing because --force was used." >&2
    return 0
  fi
  echo "Validator connection failed; installation stopped." >&2
  return 1
}

if [[ "$UPDATE_VALIDATOR" -eq 1 ]]; then
  if ! run_validator; then
    exit 1
  fi
  exit 0
fi

if ! run_validator; then
  exit 1
fi

if [[ "$SKIP_RAG" -eq 0 ]]; then
  args=(init-rag --size "$RAG_SIZE")
  [[ -z "$RAG_ARTICLES" ]] || args+=(--articles "$RAG_ARTICLES")
  [[ -z "$RAG_TIME_BUDGET_HOURS" ]] || args+=(--rag-time-budget-hours "$RAG_TIME_BUDGET_HOURS")
  [[ -z "$RAG_CONCURRENT_REQUESTS" ]] || args+=(--concurrent-requests "$RAG_CONCURRENT_REQUESTS")
  [[ -z "$RAG_CHUNK_SIZE" ]] || args+=(--chunk-size "$RAG_CHUNK_SIZE")
  [[ -z "$RAG_CHUNK_OVERLAP" ]] || args+=(--chunk-overlap "$RAG_CHUNK_OVERLAP")
  [[ -z "$RAG_CHUNK_ENCODING_MODEL" ]] || args+=(--chunk-encoding-model "$RAG_CHUNK_ENCODING_MODEL")
  [[ -z "$RAG_CATEGORY" ]] || args+=(--category "$RAG_CATEGORY")
  [[ -z "$RAG_CATEGORY_COUNT" ]] || args+=(--category-count "$RAG_CATEGORY_COUNT")
  [[ -z "$RAG_EMBEDDING_BATCH_SIZE" ]] || args+=(--embedding-batch-size "$RAG_EMBEDDING_BATCH_SIZE")
  [[ -z "$RAG_MAX_GLEANINGS" ]] || args+=(--max-gleanings "$RAG_MAX_GLEANINGS")
  [[ "$SKIP_INDEX" -eq 0 ]] || args+=(--skip-index)
  [[ "$SKIP_DOWNLOAD" -eq 0 ]] || args+=(--skip-download)
  config_args=()
  if [[ -f "$ROOT/config.toml" ]]; then
    config_args=(--config "$ROOT/config.toml")
  fi
  pyenv exec python -m wikitron "${config_args[@]}" "${args[@]}"
fi
