# WikiTron

A harness, LoRA, or similar addition to Nemotron that would let it look up facts in a vector-based RAG index of Wikipedia.

## External dependencies

The training application uses the Python standard library; validator setup uses the pinned OpenAI Python SDK. Wikipedia RAG additionally uses the pinned Microsoft GraphRAG submodule and its Python dependencies. WikiTron requires the following external tools, services, and data:

- **Python build environment:** [pyenv](https://github.com/pyenv/pyenv), [pyenv-virtualenv](https://github.com/pyenv/pyenv-virtualenv), Python 3.12.12, and the Ubuntu development packages listed below.
- **Python packaging:** `setuptools>=68` when installing the package with pip; the validator requires the pinned `openai==2.54.0` SDK, installed by `pip install -e .`.
- **Microsoft GraphRAG:** the pinned `vendor/graphrag` submodule (v3.3.0), installed into the repository pyenv by `install.sh`. GraphRAG requires Python 3.11–3.13 and installs its own dependencies.
- **Wikipedia data:** the [Wikimedia English Wikipedia dumps](https://dumps.wikimedia.org/enwiki/latest/). Downloads are stored in the ignored `rag/` directory.
- **GraphRAG models:** an OpenAI-compatible chat and embedding endpoint, or the corresponding hosted API credentials. Set `GRAPHRAG_API_KEY` in the generated workspace `.env` or in the environment.
- **Trainer build:** Git, CMake, a C/C++ compiler, and the pinned `vendor/llama-tq` submodule.
- **Hugging Face Hub CLI (`hf`):** required for Hugging Face model downloads and publishing. Install it with `python -m pip install -U "huggingface_hub"` (or use the [standalone installer](https://huggingface.co/docs/huggingface_hub/en/installation)), then run `hf auth login`. Public downloads may work without a token; private or gated repositories need a read token, and publishing needs a write token. Package dry-runs and tests do not require authentication.
- **AA benchmarks (optional):** network access to the public AA-Omniscience dataset and leaderboard, plus the relevant AA harness and credentials for private evaluations. The SVG graphs use Python's standard library and need no plotting package.
- **Vulkan trainer:** a Vulkan driver/runtime and Ubuntu packages `libvulkan-dev`, `spirv-headers`, `glslang-tools`, and `glslc`.
- **Runtime services and data:** a GGUF model checkpoint, OpenAI-compatible chat endpoints for the trainee and verifier, a vector-RAG HTTP endpoint for training evaluation, and optionally an external verifier command. These are not needed for the unit tests.
- **Validator model:** an OpenAI-compatible chat endpoint and API key. The installer tests the configured verifier with a real request; use `--skip-validator` for an offline installation.
- **Capability results:** Python's built-in SQLite database at `data/capabilities.sqlite3` by default. No MongoDB service is required because the GraphRAG workspace is file-based.

## Development setup

Install the Ubuntu build dependencies, including the Vulkan shader headers and tools:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git \
  libbz2-dev libffi-dev libsqlite3-dev libreadline-dev libncurses-dev liblzma-dev \
  libvulkan-dev spirv-headers glslang-tools glslc
```

Install [pyenv](https://github.com/pyenv/pyenv) and [pyenv-virtualenv](https://github.com/pyenv/pyenv-virtualenv), then create the isolated environment from this repository:

```bash
export PYENV_ROOT="$PWD/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)"
pyenv install 3.12.12
pyenv virtualenv 3.12.12 wikitron
pyenv local wikitron
pyenv exec python -m pip install -e .
```

Run the tests with `pyenv exec python -m unittest discover -s tests -v`.

## Managed GraphRAG process

The existing `init-rag` command prepares the Wikipedia files and GraphRAG settings. Use
`scripts/graphrag-control.py` to run and control the indexing process without manual
`SIGSTOP`/`SIGCONT` commands:

```bash
# Prepare a workspace without starting the index, if needed.
pyenv exec python -m wikitron init-rag --size large --skip-index

pyenv exec python scripts/graphrag-control.py --workspace rag/large start
pyenv exec python scripts/graphrag-control.py --workspace rag/large status
pyenv exec python scripts/graphrag-control.py --workspace rag/large progress
pyenv exec python scripts/graphrag-control.py --workspace rag/large stop
pyenv exec python scripts/graphrag-control.py --workspace rag/large restart
# refresh is an alias for restart.
pyenv exec python scripts/graphrag-control.py --workspace rag/large refresh
```

The controller runs the existing GraphRAG command in a new process group. It stores the
job payload, PID/state, result, and `process.log` in the selected `rag/` workspace on SSD;
it does not use `/tmp` for persistent process state. `stop` terminates the managed process
group, while `restart`/`refresh` starts a fresh indexing run using the existing workspace.
Downloaded dumps, converted input, settings, output, and logs remain available for the next
run. The script loads API credentials from the repository and workspace `.env` files without
writing them to the process metadata. `progress` reads the workflow report (or raw console
counters for older runs) and writes an atomic `progress.json` report in the workspace.

GraphRAG uses `concurrent_requests: 2` by default to stay below the router's request limit.
Set `[rag] concurrent_requests` in `config.toml` or pass `--concurrent-requests N` to `init-rag`
to override it. Set `[rag] chunk_size` or pass `--chunk-size 256k` to control GraphRAG text-unit
size; the default is 262,144 tokens. The compatibility runner writes an atomic `recovery.json` checkpoint after every
workflow. `restart` and `refresh`
skip completed workflows and rerun only the interrupted stage; GraphRAG's file cache remains
enabled so completed LLM calls in that stage are reused. Existing `output/stats.json` checkpoints
are also recognized when their output tables are present. Changing the input, indexing method, or
model settings invalidates the checkpoint, while changing only concurrency preserves it. A new
managed run clears the stale `progress.json` report but retains `recovery.json`, output tables,
and the LLM cache.

GraphRAG extraction also writes `item_checkpoints.sqlite3` in the workspace. Each completed
text unit stores its entity and relationship tables, so an interrupted `extract_graph` stage
can reuse those results instead of repeating LLM calls. The store is scoped to the recovery
signature; changing chunking, input, method, or model settings starts a fresh item store.
Failed extractions are not marked complete and are retried. The SQLite file is persistent
workspace state, not a temporary file.

### Optional unobtrusive mode (chat priority)

For a loopback OpenAI-compatible endpoint, managed GraphRAG jobs use **unobtrusive mode** by
default. It supervises only the RAG child process; it never pauses, resets, restarts, or cancels
the llama-router and never cancels chat requests. GraphRAG completion and embedding calls carry
the `X-WikiTron-RAG: 1` header, allowing the supervisor to distinguish them from chat in the
router's inflight events. Requests without that tag are treated as chat, so other clients also
receive priority.

When a non-RAG request appears, the supervisor terminates the RAG child and waits **120 seconds
(2 minutes)**. It then checks the router again and resumes the interrupted GraphRAG stage using
the existing recovery checkpoints. If chat is still active at that check, RAG yields again for
another 2 minutes. The supervisor remains alive during the wait, so this is an automatic resume,
not a boot-time service. `start`, `restart`, and `refresh` are the only operations that start a
job; nothing in WikiTron starts RAG when the computer starts. An explicit `stop` terminates the
supervisor and cancels the pending resume.

The behavior is configurable in `[rag]` in `config.toml`:

```toml
# Omit unobtrusive for automatic loopback detection, or set true/false explicitly.
# unobtrusive = true
unobtrusive_router_url = ""       # derived from api_base when empty
unobtrusive_yield_seconds = 120
unobtrusive_poll_seconds = 5
```

`unobtrusive = false` disables supervision, which is useful for external APIs. Setting it to
`true` enables it for an external endpoint too; the supervisor then uses the local router by
default, or the URL in `unobtrusive_router_url` when a different router should be observed. The
equivalent `init-rag` options are `--unobtrusive` /
`--no-unobtrusive`, `--unobtrusive-router-url`, `--unobtrusive-yield-seconds`, and
`--unobtrusive-poll-seconds`. The same overrides are available on `graphrag-control.py` before
the subcommand, for example:

```bash
pyenv exec python scripts/graphrag-control.py --workspace rag/large \
  --no-unobtrusive start
pyenv exec python scripts/graphrag-control.py --workspace rag/large \
  --unobtrusive-yield-seconds 120 start
```

The workspace's gitignored `unobtrusive.json` records the current `running`, `yielded`, `stopped`,
or terminal state, the router URL, and the next resume time. `graphrag-control.py status` includes
this information, and `progress` includes it in the report. Supervisor messages are appended to
`process.log`. Router snapshot failures are logged and do not stop the RAG child or the router.

### Editable corpus and extraction parameters

`[rag]` accepts `category`, `category_count`, `rag_time_budget_hours`, `chunk_size`,
`chunk_overlap`, `chunk_encoding_model`, `embedding_batch_size`, and `max_gleanings`.
The defaults are `category = "auto"`, `category_count = 3`, `rag_time_budget_hours = 24`,
`chunk_size = 262144`, `chunk_overlap = 100`, `chunk_encoding_model = "o200k_base"`,
`embedding_batch_size = 4`, and `max_gleanings = 0`. Use `category = "all"` for the complete
selected dump, or a comma-separated value such as `category = "Test Category A,Test Category B"` for an
explicit corpus. Automatic mode asks the configured validator to choose categories using the
lowest-rated subjects from the latest completed training or capability run. The validator
also receives the RAG-only time budget and current indexing settings, and returns categories
in priority order. The selected categories are saved in `conversion.json` and the package
manifest so rebuilding a package uses the same corpus. Main-training runs reuse a matching
saved automatic selection, or resolve a new one from the model's saved weaknesses; the
resulting list is stored on the run and reused when a paused run resumes. For a new
main-training run using the default HTTP retriever, a positive `rag_time_budget_hours`
also prepares the GraphRAG corpus before question generation; local/Hugging Face
retrievers and resumed runs keep their existing corpus.

When a validator client is available and `rag_time_budget_hours` is greater than zero,
`init-rag` runs the corpus-planning stage before conversion. The planner reads main-namespace
articles, deduplicates page IDs across categories and shards, tokenizes with the configured
tokenizer, and estimates conversion, embedding, extraction, and community-report costs. It
writes the selected article IDs and estimate to `corpus_plan.json`; conversion and index
checkpoints include the plan signature so a changed budget or corpus rebuilds the index.
`articles` remains an optional hard cap, while `rag_time_budget_hours = 0` disables planning
and preserves the original category/article-limit behavior. The budget is an indexing-cost
estimate for corpus selection, not a hard process deadline; GraphRAG's existing
`timeout_seconds` setting remains the process timeout.

The planner uses `rag/<size>/cost_profile.json` when present. Its rates are seconds per
article, chunk, or token and can be replaced with hardware measurements:

```json
{
  "conversion_seconds_per_article": 0.01,
  "embedding_seconds_per_chunk": 1.0,
  "extraction_seconds_per_token": 0.001,
  "community_seconds_per_chunk": 0.1,
  "overhead_seconds_per_article": 0.0
}
```

Without a profile, the planner records that it is using built-in estimates rather than
claiming a hardware measurement. Category filtering reads direct `[[Category:...]]` links
from article wikitext; it does not recursively expand subcategories. Changing the category
selection, time budget, chunking, embedding batch size, gleaning count, or cost profile
invalidates the affected conversion/index checkpoint. The `init-rag` command exposes these
as `--category`, `--category-count`, `--rag-time-budget-hours`, `--chunk-size`,
`--chunk-overlap`, `--chunk-encoding-model`, `--embedding-batch-size`, and `--max-gleanings`;
`install.sh` uses the corresponding `--rag-*` options. The standalone package installer
accepts the same GraphRAG settings and uses the saved category selection and corpus plan.

### GraphRAG progress and context windows

`progress.json` reports two different levels of progress. The top-level `completed`, `total`, and
`percent` fields describe items in the active workflow, such as `extract_graph`. The nested
`pipeline` object records completed workflows and `pipeline.percent` is a stage-count estimate,
not a weighted measure of LLM work. For example, three completed workflows out of ten is 30%
pipeline progress even when extraction is only 0.06% through its items. A workflow reaching 100%
therefore does **not** mean the whole RAG index is complete: every workflow, including embeddings,
must finish. The managed `progress` command preserves this workflow report and adds the current
process state; older runs without a JSON report fall back to the raw log counter.

GraphRAG chunking and the chat model's context window are separate settings. The default
`[rag] chunk_size` is **262,144 tokens (256K)**; use `--chunk-size 256k` or another positive
integer/K-suffixed value with `init-rag` to override it. The standalone installer accepts the
same `--chunk-size` option. Existing workspaces retain their settings until `init-rag` is run
again; changing the chunk size invalidates the old recovery signature and starts a fresh item
checkpoint store. GraphRAG's chunking overlap remains configured in
its workspace `settings.yaml`.

A large chunk reduces the number of extraction calls, but it does not guarantee a one-week
index. Actual runtime depends on model throughput, output/gleaning size, concurrency, caching,
and unobtrusive yields. The 256K value is an optimization choice, not a claim that every
formatted prompt fits in one model request; GraphRAG and the serving endpoint remain responsible
for their own limits.

The Oracle Chonk launcher configures 524,288 tokens, while the pinned model card and `params.json`
describe a 1,048,576-token native window. Thus 512K is a serving choice for Chonk's general
conversations, not a requirement for GraphRAG. Recovery did not change the serving configuration.

## Progress reports

WikiTron workers share the same JSON progress format: component, stage, status, completed/total
counts, and a derived percentage. Reports are written atomically so they can be read while a job
is running. Use the generic reader for a report or a raw GraphRAG/LoRA log:

```bash
pyenv exec python -m wikitron progress --file rag/large/progress.json
pyenv exec python -m wikitron progress --file artifacts/batch/trainer.log
```

| Worker | Progress artifact |
| --- | --- |
| GraphRAG | `progress.json` in its workspace |
| Batch and combined pipelines | `progress.json` beside `state.json` in the output directory |
| Capability/question generation and regression | `<database>.progress.json` |
| Main validator-driven training (the large question set) | `progress.json` under its output directory |
| LoRA training | `<output-prefix>.progress.json` plus `<output-prefix>.trainer.log` |
| Dataset generation and evaluation | Corresponding output directory or evaluation-output sidecar |

These files are gitignored and remain available after paused, stopped, or completed runs.

## Training application

The training application uses the Python standard library at runtime; validator setup uses the OpenAI Python SDK. Copy `config.example.toml` to `config.toml` to adjust the model endpoints, model IDs, dataset sizes, and paths. The configuration covers the trainee, a separate verifier, vector-RAG retrieval, and trainer resource limits. Set `verifier_command` to use an external verifier command instead of the verifier chat model.

Initialize the pinned trainer submodule and build it from the repository root. Vulkan can be disabled for a CPU-only build; set `training.resources.gpu_layers = 0` in that case.

```bash
git submodule update --init --recursive
cmake -S vendor/llama-tq -B vendor/llama-tq/build -DGGML_CUDA=OFF -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build vendor/llama-tq/build -j2 --target llama-finetune llama-cli
```

The chat endpoints must implement OpenAI-compatible chat completions. Both a base URL such as `http://127.0.0.1:8000/v1` and a full `/chat/completions` URL are accepted. The retriever accepts `{"query": "...", "limit": 3}` and returns either a JSON list or `{"results": [...]}`. A verifier returns JSON with boolean `correct`, `rag_used`, and `evidence_supported` fields and an optional string `reason`.

Generate the regression, training, and held-out validation sets, train, and evaluate sequentially:

```bash
pyenv exec python -m wikitron --config config.toml generate
pyenv exec python -m wikitron --config config.toml train
pyenv exec python -m wikitron --config config.toml evaluate --input data/final_validation.jsonl
```

Use `run` to perform all three steps in one invocation. Tests use fake clients and commands; they do not require model inference or a running RAG service. Generated datasets, adapters, evaluation results, local configuration, and downloaded environments are ignored by Git.

The input GGUF checkpoint is configurable with `training.model_path` or the `--input-model` option on `train`, `run`, `main-train`, `batch`, and saved schedules. This lets the same workflow train a different compatible checkpoint without editing the trainer command.

### Model input and Hello world validation

`--input-model` accepts either a local GGUF path or a Hugging Face `namespace/repo` ID. Hugging Face inputs are downloaded with the `hf` CLI into `models/<namespace>__<repo>/` by default; use `--model-output-dir` to change the cache. Select a particular file with `--model-file` (required when a repository contains multiple GGUF files), and optionally pin `--model-revision`. Local paths are used directly.

Before training, WikiTron checks the GGUF header and runs a bounded `Hello world` generation with the pinned `llama-cli` binary. Build that binary alongside the trainer:

```bash
cmake --build vendor/llama-tq/build -j2 --target llama-cli
```

From inside the WikiTron repository folder, authenticate the Hugging Face CLI:

```bash
pyenv exec hf auth login
```

You can preflight either input form without starting training:

```bash
pyenv exec python -m wikitron prepare-model --input-model jindra12/example-model --model-file model.gguf
pyenv exec python -m wikitron prepare-model --input-model /path/to/model.gguf
```

The command prints the resolved path, source, download status, and validation output. Use `--skip-model-validation` only when you intentionally want to defer the inference check. The same resolution and validation happen automatically in training, batch, and saved-schedule runs.

Inspired by Microsoft's smarter RAG product and similar approaches to token embeddings, WikiTron would combine Nemotron with a local copy of Wikipedia and package the result as a single model—one that looks things up obsessively and might beat Claude.

## Resumable batch windows and schedules

The existing `run` command still performs one uninterrupted pipeline. Use `batch` when a pipeline must stop at a time boundary and continue later without starting over:

```bash
# Run only inside 05:00–09:00 Europe/Prague; without --wait, cron can invoke it later.
pyenv exec python -m wikitron --config config.toml batch \
  --pipeline main-train --start 05:00 --end 09:00

# Or run for a relative duration: 30m, 1h, 2d, or a compound value such as 1h30m.
pyenv exec python -m wikitron --config config.toml batch --pipeline run --for 1h
```

Batch progress is stored in the gitignored `artifacts/batch/` directory. `report.md` is the human-readable status report, `state.json` is the resumable state, `progress.json` contains current counts and percentages, and `trainer.log` contains trainer output. A paused LoRA run is resumed with the trainer's native `--resume` checkpoint support. `main-train` also resumes its saved SQLite run and capability-regression run. Use `--reset` to discard the saved batch progress and start a fresh pipeline; it does not delete the schedule registry.

For recurring and one-off jobs, `schedule` provides create, read, update, and remove operations. The registry is `artifacts/batch/schedules.json` by default (override with `--registry`):

```bash
# Every day, run main-train for four hours.
pyenv exec python -m wikitron schedule add --name nightly \
  --kind interval --every 1d --for 4h --pipeline main-train

# Run once at an ISO start time.
pyenv exec python -m wikitron schedule add --name release-check \
  --kind once --at 2026-12-31T05:00:00+01:00 --for 1h

pyenv exec python -m wikitron schedule list
pyenv exec python -m wikitron schedule show --id SCHEDULE_ID
pyenv exec python -m wikitron schedule update --id SCHEDULE_ID --disable
pyenv exec python -m wikitron schedule remove --id SCHEDULE_ID
```

`schedule run` is intended to be called from cron every minute; it does not require a separate daemon. New schedules are managed by default, so each due job runs in its own SSD-backed process instead of being paused with `SIGSTOP`/`SIGCONT`. Use `--no-managed` when adding or updating a schedule to retain the older synchronous time-window behavior. Each job has its own gitignored report under `artifacts/batch/runs/SCHEDULE_ID/report.md`. Interval jobs advance to the next interval after an attempt; one-off jobs are marked complete after a completed or failed attempt. Use `--enable`/`--disable` to update a job without removing it.

Managed schedules use the same process controller as GraphRAG. The registry records the active run ID, while `artifacts/batch/runs/SCHEDULE_ID/` stores `process.json`, `process-result.json`, `process.log`, `schedule-result.json`, the resumable batch `state.json`, `progress.json`, and `report.md` on SSD. Cron launches a new managed invocation when the previous one has finished; a paused or stopped batch reuses its output directory and saved checkpoints. There are no manual `SIGSTOP`/`SIGCONT` pauses. `SIGTERM`/`SIGKILL` are used only to terminate a managed process group, and the trainer still uses its native SIGTERM checkpoint handling at a batch deadline.

Inspect, stop, or immediately restart a managed schedule with:

```bash
pyenv exec python -m wikitron schedule status --id SCHEDULE_ID
pyenv exec python -m wikitron schedule stop --id SCHEDULE_ID
pyenv exec python -m wikitron --config config.toml schedule restart --id SCHEDULE_ID
```

`schedule restart` stops the current process group and starts a fresh managed invocation using the saved batch state. `schedule run` performs the due-job launch/resume pass; it does not start a duplicate while the active process is running.

## Validator model connection

`install.sh` configures the verifier through the OpenAI Python SDK and asks for the chat base URL, API key, model ID, and optional `reasoning_effort`. It saves non-secret settings in the ignored `config.toml` and the key as `WIKITRON_VALIDATOR_API_KEY` in the ignored `.env`; credentials are not committed. The setup sends a request asking for exactly `Hello`, reports success or failure with elapsed seconds, and returns a nonzero status on failure.

A failed connection stops installation unless `--force` is supplied. Use `--skip-validator` for an offline/RAG-only installation. To update only the validator connection without initializing Wikipedia RAG, run:

```bash
./scripts/update-validator.sh
```

For non-interactive automation, pass the validator options directly (prefer `--validator-api-key-file` over putting a secret in the command line):

```bash
./install.sh --skip-rag \
  --validator-url http://127.0.0.1:10110/v1 \
  --validator-api-key-file /path/to/api-key \
  --validator-model chonk \
  --validator-reasoning low
```

The same options are available to `scripts/validate-validator.py`; `--force` continues after a failed test, while `--update-validator` limits the installer to validator setup and testing.

The validator is treated only as an OpenAI-compatible chat-completions endpoint. WikiTron sends ordinary chat requests and does not assume a particular tool schema or search provider. The validator deployment should provide web search and Wikipedia RAG capabilities for the workflows described here; those capabilities are documentation requirements, not code dependencies.

## Capability regression ratings

The capability-suite idea is credited to [NullSpace-LoRA](https://github.com/hensmth/nullspace-lora), which uses 64 plain-text anchors to measure and limit LoRA drift and forgetting. WikiTron applies that regression idea to model capabilities.

The `capabilities` command asks the validator to generate a suite of prompts, reference answers, and abilities (64 by default, in bounded batches). Validator generation and grading requests omit `max_tokens`, so WikiTron does not impose a token limit. Each batch is retried with a correction message until it contains exactly the requested number of valid examples, up to five attempts per batch. It then asks the original and trained models to answer the same prompts and asks the validator to rate both answers from 0 to 100. Results are stored in the repo-local, gitignored SQLite database `data/capabilities.sqlite3`, with run statistics in `capability_runs` and per-prompt ratings in `capability_results`.

Set up the persistent TOML configuration and database with the idempotent setup script. It creates `config.toml` from the example when necessary, preserves existing settings, and initializes the database without deleting prior runs:

```bash
./scripts/setup-capabilities.py
# Reset only the capability tables when a fresh benchmark is wanted:
./scripts/setup-capabilities.py --reset-db
```

The script also accepts `--count`, `--capabilities`, `--batch-size`, `--database`, and baseline/candidate URL, model, and API-key-environment options.

Run the rating workflow with:

```bash
pyenv exec python -m wikitron capabilities \
  --capabilities "test-capability-a, test-capability-b, test-capability-c" \
  --count 64
```

By default, both model clients use `[trainee]`. To compare distinct endpoints, add `[capabilities.baseline]` and `[capabilities.candidate]` client tables as shown in `config.example.toml`. Use `--database` and `--batch-size` to override the storage path and generation batch size.

The rating gate is `candidate mean >= baseline mean - 2 × baseline population standard deviation`. For example, an original-model mean of 65 with a standard deviation of 2 gives a minimum trained-model mean of 61. The command exits nonzero when this gate fails. Each run also records the individual answers, ratings, reasons, model IDs, and threshold.

## Main validator-driven training

The `main-train` command runs the full baseline and AGENTS/Wikipedia-RAG experiment. It generates **3,000 questions by default** (configurable with `--questions` or `question_count`), using bounded validator batches without a client-side token limit. Each batch is retried until it contains exactly the requested number of valid questions, up to five attempts per batch. The validator receives a system prompt requiring online verification from a reputable source (preferably Wikipedia-like), forbidding unverified test questions, and requiring it to stop when internet access is unavailable. WikiTron calls the validator with ordinary OpenAI-compatible chat requests; the initial validator connection test still asks only for exactly `Hello`.

When `[rag] category` is `auto` or an explicit category list is configured, the validator
selects or reuses the corpus categories before question generation. Every generated question
must use one of those exact category names, and the list is saved with the SQLite run so
resumed runs and later publishing use the same topics. With `category = "all"`, question
generation remains unconstrained.

The root `AGENTS.md` policy requires the original trainee to doubt everything it knows and to look up every fact in the Wikipedia vector RAG, including extremely basic facts. The workflow first answers and grades the baseline, then answers and grades the AGENTS/RAG run. Only after the improvement gate passes does it train LoRA on revision examples containing the baseline answer and the AGENTS/RAG answer. The validator performs its own research through its configured tools; WikiTron does not hardcode a validator search provider.

Set up the persistent configuration and result tables with:

```bash
./scripts/setup-main-training.py
# Optional fresh result tables:
./scripts/setup-main-training.py --reset-db
```

No Google API key or search-provider configuration is required. A GGUF checkpoint and the configured trainer are required unless `--skip-training` is used.

Run the experiment with:

```bash
pyenv exec python -m wikitron --config config.toml main-train
# Small evaluation without invoking the trainer:
pyenv exec python -m wikitron --config config.toml main-train --questions 4 --skip-training
```

The workflow stores progress incrementally in `data/capabilities.sqlite3` (or the configured database), writes generated data under `data/main-training/`, and records baseline/AGENTS-RAG answers, validator sources, ratings, and Wikipedia retrieval evidence. It performs these gates:

1. **Improvement:** the AGENTS/RAG mean must be at least `baseline mean + 2.5 × baseline population standard deviation` (configurable with `improvement_std_dev`). If this fails, the run stops before LoRA training and the regression suite.
2. **64-script non-regression:** after the optional LoRA training step, the existing capability workflow compares the original and configured candidate models on the same 64 prompts. The candidate mean must be at least `baseline mean - 2 × baseline population standard deviation` (configurable with `regression_std_dev`). Both gates must pass for a successful command exit.

By default, training uses `[training]` and the regression candidate uses `[trainee]` or `[capabilities.candidate]`. To evaluate a separately served LoRA adapter, configure `[main_training.candidate]`; WikiTron does not restart or reconfigure the serving stack automatically.

## Pre-publish AA benchmarks

`prepublish` runs the selected benchmarks and writes `benchmark-results.json` plus SVG comparison graphs using only Python's standard library. The trained model is identified by `--model-name`; the checkpoint used for training is identified by `--input-model`. Neither value is hardcoded.

The [AA-Omniscience public v1.1 subset](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1) contains 300 questions (methodology: [AA-Omniscience paper](https://arxiv.org/abs/2511.13029)). WikiTron downloads that CSV by default, asks the configured candidate model to answer each question without tools, using a temperature of 0 and no client-side token limit, and uses the configured validator to classify correct, incorrect, partial, and abstained answers. The candidate prompt instructs it to abstain when uncertain. The net score is `100 × (correct − incorrect) / total`; partial and abstained answers remain in the denominator but do not add points. WikiTron also reads the public [Artificial Analysis leaderboard](https://artificialanalysis.ai/evaluations/omniscience) for comparison models. The full AA evaluation can be private; the graph is explicitly a public-subset comparison, not a claim that WikiTron ran the complete official evaluation. Leaderboard scores come from the full evaluation, so the comparison is indicative rather than an official ranking.

When a main-training run has saved categories, `prepublish` asks the validator to select
AA-Omniscience domain/subtopic pairs closest to those categories and filters the questions
before evaluation. Use `--run-id` to choose the training run explicitly, or `--category` to
override the list. The selected topics and categories are recorded in the benchmark results.

```bash
pyenv exec python -m wikitron prepublish \
  --model-name jindra12/WikiTron-Nemotron \
  --input-model models/model.gguf \
  --benchmark aa-omniscience \
  --limit 300
```

Use `--dataset /path/to/aa.csv` for an offline copy and `--comparison-count 0` for a local-only graph. To run an AA harness such as ITBench-AA or another AA benchmark test, supply its command with `--benchmark aa --aa-command`. The command may use `{model_name}`, `{input_model}`, and `{output_dir}` placeholders and must print one JSON object with a numeric `score` and an optional `comparisons` list:

```bash
pyenv exec python -m wikitron prepublish \
  --model-name jindra12/WikiTron-Nemotron \
  --input-model models/model.gguf \
  --benchmark aa \
  --aa-command 'python /path/to/aa-harness.py --model {model_name} --input-model {input_model}'
```

AA evaluations marked private still require their own dataset, credentials, or harness; WikiTron does not pretend that every AA test is open. Repeating `prepublish` overwrites the same artifacts rather than duplicating them.

## Publishing a passed model

After a main-training run passes both the 2.5-standard-deviation improvement gate and the capability regression gate, install and authenticate the Hugging Face CLI if you have not already. Run these commands from inside the WikiTron repository folder:

```bash
pyenv exec python -m pip install -U "huggingface_hub"
pyenv exec hf auth login
```

Stage and upload a package with the final command (replace the example run ID and repository name):

```bash
pyenv exec python -m wikitron publish \
  --repo-id jindra12/WikiTron-Nemotron \
  --run-id 1 \
  --adapter artifacts/adapter.lora.gguf \
  --rag-workspace rag/small \
  --rag-repo-id jindra12/WikiTron-Wikipedia-RAG \
  --base-model your-namespace/base-model \
  --model-name jindra12/WikiTron-Nemotron \
  --input-model models/model.gguf \
  --benchmark-dir artifacts/prepublish
```

Use `--rag-file rag/small/input/wikipedia.jsonl` instead of `--rag-workspace` to include the RAG source directly. Add `--dry-run` to stage the package without uploading, or `--private` to create a private Hub repository. The package contains the LoRA adapter, exact RAG installer/manifest, training and testing prompts and JSONL data, baseline-versus-candidate metrics, capability regression results, pre-publish benchmark results and graphs, `AGENTS.md`, a model card, license, and Hugging Face LFS attributes. The chosen model name and input checkpoint are recorded in the model card and `package-manifest.json`. The package uses the AGENTS policy snapshot stored with the run. The base GGUF checkpoint and credentials are not included.
The model package includes `categories.json`, evaluation metadata, and a model-card section
recording the exact training and RAG categories.

`--rag-repo-id` additionally uploads a separate Hugging Face **dataset** containing the exact
RAG input when available, source/conversion metadata, sanitized settings, the pinned installer,
and a README documenting the categories. Its `manifest.json` points the installer at the
included input so the published corpus can be rebuilt without downloading the dump again.
Use `--dry-run` to stage both packages without uploading either one.

The package also records speed measurements for the baseline test, AGENTS/RAG test, and LoRA test. Each measured phase includes prompt count, mean and median seconds per prompt, and tokens/second when the API reports completion-token usage. AGENTS/RAG and LoRA timings include Wikipedia retrieval; retrieval-only means are stored separately. These values appear in the model card, `evaluation.json`, and `package-manifest.json`. Runs created before timing capture are marked `not_measured` rather than assigned invented values.

## Local and Hugging Face RAG input

The pipeline can use the existing HTTP retriever or a local/Hugging Face input. Pass `--rag-input` to `run`, `evaluate`, `main-train`, `batch`, or saved schedules. Local JSONL, JSON, CSV, and Parquet files are indexed with SQLite FTS5; Hugging Face repositories are downloaded with the `hf` CLI. Use `--rag-file` to select a file, `--rag-revision` to pin a revision, and `--rag-output-dir` / `--rag-index` to change the cache and index locations. `--no-retriever` disables retrieval.

```bash
pyenv exec python -m wikitron evaluate --input data/final_validation.jsonl \
  --rag-input rag/small/input/wikipedia.jsonl --rag-index rag/local.sqlite3
pyenv exec python -m wikitron evaluate --input data/final_validation.jsonl \
  --rag-input datasets/namespace/wikipedia-rag --rag-file passages.jsonl
```

## Wikipedia GraphRAG

`init-rag` downloads Wikimedia article shards, plans and converts them to GraphRAG JSONL, and runs Microsoft GraphRAG. The pinned dependency is `vendor/graphrag` at v3.3.0; pipeline retrieval can instead use the local/Hugging Face input described above. `rag_time_budget_hours` applies only to this RAG corpus/indexing stage, not to LoRA training or evaluation.

The size presets select bounded sets of Wikimedia multistream shards. Exact article counts and compressed sizes vary as Wikimedia publishes new dumps:

| Size | Selected data |
| --- | --- |
| `small` | First article shard (about 302 MB compressed in the current dump) |
| `medium` | First two article shards |
| `large` | First five article shards |

By default, every workspace is stored under the gitignored `rag/<size>/` directory in the repository (relative roots are resolved from the repository root). It contains the downloaded dumps, `input/wikipedia.jsonl`, GraphRAG settings, cache, and index output. Existing downloads and matching conversion/index manifests are reused; `--force` reconverts and reindexes. Use `--skip-download` for an offline rerun and `--skip-index` to prepare only the input bundle.

Run the installer with a selected bundle size:

```bash
./install.sh --rag-size small --rag-articles 1000
./install.sh --rag-size medium
./install.sh --rag-size large --skip-index
```

Or run the command directly from the repository root:

```bash
pyenv exec python -m wikitron --config config.toml init-rag --size small --articles 1000
```

By default, `init-rag` uses the `[verifier]` OpenAI client for GraphRAG: its URL, model, and `api_key_env` are copied into the GraphRAG settings, and the validator key from the repository's ignored `.env` is passed to GraphRAG. Set `use_validator = false` in `[rag]` to use the standalone `api_base`, `model`, and `api_key_env` settings instead. The embedding model must be available at that endpoint; on this box, `[rag]` uses `embedding_model = "oracle-embedding"` with the validator router. CLI `--api-base` and `--model` remain explicit overrides.

Run the intended installer with the validator options (the saved validator key is reused, and supplying options makes the validator check non-interactive):

```bash
./install.sh --rag-size large \
  --validator-url http://127.0.0.1:10110/v1 \
  --validator-model chonk \
  --validator-reasoning low
```

GraphRAG indexing needs an API key in `rag/<size>/.env` or the environment when validator integration is disabled. A custom dump can be supplied with `--dump-url`; `articles = 0` in `[rag]` means all articles in the selected shards.

The pinned GraphRAG release stores structured input as nested Parquet data. WikiTron's compatibility launcher removes that redundant nested copy for flat JSONL rows, and conversion escapes Unicode line separators. This keeps large Wikipedia indexes readable with the pinned PyArrow version and prevents valid article text from being split into malformed JSONL rows.

## GraphRAG Zero

Microsoft's GraphRAG Zero adds graph-guided retrieval to vector RAG, using connected topics and entities to retrieve broader context.

[Download the GraphRAG Zero notes](doc/graphrag-zero.md).

## Why WikiTron?

Storing facts in model parameters can require substantial capacity. Research on fact memorization estimates that memorizing all Wikidata facts would require about 1000B non-embedding parameters for 100 epochs, supporting the use of external retrieval.

[Read the supporting argument and source](doc/llm-bloat.md).

## Fact evaluation

WikiTron will use a claim–evidence–verdict loop to check factual claims against retrieved evidence before answering.

[Read the fact-evaluation design](doc/fact-evaluation.md).

## Training and validation

The LoRA workflow uses a configurable base-prompt regression set, a large configurable training set, and a held-out final validation set.

[Read the training and validation design](doc/training-validation.md).

## GGUF LoRA training

`llama-tq` is the selected GGUF-native LoRA trainer and is included as a pinned submodule at `vendor/llama-tq`. It trains directly on quantized GGUF checkpoints, including Cascade's MoE and Mamba layers, on CPU and Vulkan.

[Read the selection rationale and hardware validation](doc/lora-training.md).
