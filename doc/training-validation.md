# Training and validation design

## Dataset roles and sizes

Keep three disjoint sets:

| Set | Purpose | Size |
| --- | --- | --- |
| Regression (base prompts) | Configurable base prompts and answers for agentic coding, cybersecurity/terminal work, and math/STEM; a quick before/after gate | `BASE_PROMPT_SET_SIZE` (default: 64) |
| Training | LoRA examples, including AGENTS-guided RAG traces | `TRAINING_SET_SIZE` (default: 4096) |
| Final validation | Held-out examples for the final base-versus-LoRA comparison | `FINAL_VALIDATION_SET_SIZE` (default: 512) |

All three sizes are parameters; do not hard-code them in the training scripts. The defaults are reasonable starting points for an initial run and can be adjusted for compute and topic coverage. The base-prompt regression examples are not a substitute for either the training set or the final validation set. Keep final validation examples out of training and adaptive generation.

Topic lists for the regression and generated sets are configurable and can be expanded.

## Two-model workflow

1. The base model generates candidate answers for `BASE_PROMPT_SET_SIZE` regression prompts covering the three target capability areas.
2. The base model generates an initial 64-prompt AGENTS-guided batch, then expands it to `TRAINING_SET_SIZE`. The policy requires the model to doubt everything it knows and to look up every fact in the Wikipedia vector RAG, even for extremely basic facts; other topics can be added or changed.
3. A second, evaluator model grades correctness and RAG behavior. In adaptive mode, it identifies the tested model's strong and weak areas and selects additional topics and questions accordingly.
4. Train the LoRA on the large training set, then compare base and LoRA on the final validation set using identical prompts and generation settings.

The input GGUF checkpoint is configurable through `training.model_path` or `--input-model` on `train`, `run`, `main-train`, `batch`, and saved schedules, so a different compatible checkpoint can be trained without changing the workflow. The value can be a local GGUF path or a Hugging Face `namespace/repo` ID. Hugging Face inputs use the `hf download` CLI and are cached under `models/` by default; `--model-file`, `--model-revision`, and `--model-output-dir` select the file, revision, and cache. Before training, WikiTron checks the GGUF header and runs a bounded `Hello world` generation with `llama-cli`. Use `prepare-model` to perform that preflight independently, or `--skip-model-validation` to defer it.

The main `main-train` workflow treats the validator only as an OpenAI-compatible chat-completions endpoint. WikiTron sends ordinary chat requests and does not implement or assume a particular validator search provider or tool schema. The validator deployment should provide web search and Wikipedia RAG capabilities for dataset generation and grading; these are documentation requirements, not code dependencies. Its system prompt requires online verification from a reputable source (preferably Wikipedia-like), forbids unverified test questions, and requires the validator to stop when internet access is unavailable. The validator's initial connection check remains a separate exact-`Hello` test.

Question generation requires at least one weak area. If no saved weak areas are available, `main-train` stops before calling the validator instead of inventing placeholder topics.

GraphRAG uses that same validator OpenAI client by default. `[rag] use_validator = true` copies the verifier URL, model, and API-key environment variable into the GraphRAG configuration; the key remains in the ignored repository `.env`. Set `embedding_model` to an embedding model available at the validator endpoint (`oracle-embedding` on this box). To use a separate RAG endpoint instead, set `use_validator = false` and configure `api_base`, `model`, and `api_key_env`. Run the intended installer with non-interactive validator options, for example `./install.sh --rag-size large --validator-url http://127.0.0.1:10110/v1 --validator-model chonk --validator-reasoning low`. The installer passes `config.toml` to `init-rag`; direct CLI use should likewise include `--config config.toml` before the subcommand.

Managed GraphRAG jobs can use optional unobtrusive mode to give chat priority. Loopback endpoints enable it automatically; external APIs can set `[rag] unobtrusive = false`. When chat appears, the RAG child yields for 120 seconds and then resumes from its recovery checkpoint unless explicitly stopped. The mode does not start at boot and does not pause, reset, restart, or cancel the llama-router. See `README.md` for the configuration keys, CLI overrides, and `unobtrusive.json` status file.

The workflow is: the validator generates questions; the original trainee answers; the validator grades the baseline; the original trainee answers with AGENTS and Wikipedia RAG; the validator grades those answers; and, only if the AGENTS/RAG mean improves by at least 2.5 baseline population standard deviations, WikiTron trains LoRA on revision examples containing the baseline answer and the AGENTS/RAG answer. The 64-script regression runs after the optional training step.

Validator generation and grading requests omit `max_tokens`. Both the main question batches and the 64-prompt capability batches are retried with a correction message until they contain exactly the requested number of valid examples, up to five attempts per batch.

The main experiment has two gates: the AGENTS/RAG run must improve by at least 2.5 baseline population standard deviations, and the 64-script capability run cannot be more than 2 baseline population standard deviations worse. Both use the same prompts for baseline and candidate answers.

## AGENTS and RAG grading

The AGENTS policy and grading should cover:

- final-answer correctness;
- an actual, relevant vector-RAG retrieval call, rather than merely mentioning RAG;
- evidence and citation support for factual claims;
- unsupported or contradicted claims;
- a concise claim → query → evidence → verdict reasoning trace for CoT training.

RAG is required for externally verifiable factual claims. Math and code can use deterministic tools where appropriate.

## Final validation

The final validation set is held out from training and adaptive generation. Evaluate the base model and the LoRA adapter on the same examples and settings, and report correctness, RAG usage, evidence support, and regressions. The base-prompt regression set remains a quick gate, while the larger final validation set is the release check.

## Resumable batch windows and schedules

`batch` adds a deadline to the same generate/train/evaluate or validator-driven pipeline. Clock windows use `HH:MM` and default to `Europe/Prague`; overnight windows are supported. Relative durations accept `s`, `m`, `h`, `d`, and `w` suffixes, including compound values such as `1h30m`.

```bash
python -m wikitron batch --pipeline main-train --start 05:00 --end 09:00
python -m wikitron batch --pipeline run --for 1h
```

The gitignored `artifacts/batch/report.md` report shows the current status, stage progress, window, and details. `state.json` preserves progress and `trainer.log` preserves trainer output. At a deadline, the trainer receives SIGTERM and saves its native LoRA checkpoint; the next invocation uses `--resume`. The validator-driven workflow also resumes its SQLite main-training and capability-regression runs. Pass `--reset` to start a fresh batch rather than silently discarding saved progress.

Schedules provide CRUD for recurring intervals and single events. The default registry is the gitignored `artifacts/batch/schedules.json`:

```bash
python -m wikitron schedule add --name nightly --kind interval --every 1d --for 4h
python -m wikitron schedule add --name once --kind once \
  --at 2026-12-31T05:00:00+01:00 --for 1h
python -m wikitron schedule list
python -m wikitron schedule update --id SCHEDULE_ID --disable
python -m wikitron schedule remove --id SCHEDULE_ID
```

Run `python -m wikitron schedule run` from cron every minute to execute due jobs. New schedules are managed by default: each job gets an SSD-backed process under `artifacts/batch/runs/SCHEDULE_ID/`, including `process.json`, `schedule-result.json`, `state.json`, and `report.md`. Cron can launch, inspect, stop, and restart the whole pipeline without `SIGSTOP`/`SIGCONT`; a later invocation resumes the saved batch state and checkpoints. Use `schedule status`, `schedule stop`, or `schedule restart` with `--id SCHEDULE_ID` for manual control. `--no-managed` selects the older synchronous time-window behavior. Removing a schedule does not delete its reports or checkpoints.

## Pre-publish benchmarks

The `prepublish` command runs AA benchmarks and writes deterministic JSON and SVG comparison artifacts. `--model-name` identifies the trained model and `--input-model` identifies the GGUF checkpoint used for training; both are parameters, not static values.

The default `aa-omniscience` benchmark uses the public 300-question [AA-Omniscience v1.1 subset](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1) and the public [Artificial Analysis leaderboard](https://artificialanalysis.ai/evaluations/omniscience). Candidate requests use a no-tools abstention prompt, temperature 0, and no client-side token limit. It reports accuracy, hallucination rate, and the AA Omniscience net score `100 × (correct − incorrect) / total` for that subset. Partial and abstained answers count in the denominator but add no points. Other AA evaluations can be private and require their own harness or credentials. The leaderboard contains full-evaluation scores, so its comparison is indicative rather than an official public-subset ranking.

```bash
python -m wikitron prepublish \
  --model-name jindra12/WikiTron-Nemotron \
  --input-model models/model.gguf \
  --benchmark aa-omniscience
```

For another AA benchmark test, use `--benchmark aa --aa-command 'python /path/to/harness.py --model {model_name} --input-model {input_model}'`. The harness must print JSON containing a numeric `score` and may include a `comparisons` list. The command supports `{output_dir}` as well. Repeating the command overwrites the same result and graph files.

## Hugging Face publication

A run is publishable only after both the improvement and capability non-regression gates pass. Publishing uses the Hugging Face Hub CLI (`hf`). From inside the WikiTron repository folder, users must install it and authenticate before uploading:

```bash
python -m pip install -U "huggingface_hub"
hf auth login
```

The final command stages and uploads the package:

```bash
python -m wikitron publish \
  --repo-id jindra12/WikiTron-Nemotron \
  --run-id 1 \
  --adapter artifacts/adapter.lora.gguf \
  --rag-workspace rag/small \
  --base-model your-namespace/base-model \
  --model-name jindra12/WikiTron-Nemotron \
  --input-model models/model.gguf \
  --benchmark-dir artifacts/prepublish
```

Replace the example run ID, repository name, adapter path, base model, trained model name, and input checkpoint with the values from the passed run. Use `--rag-file` to include a JSONL or XML.bz2 RAG source directly, `--dry-run` to stage without uploading, and `--private` for a private repository. The package includes the adapter, exact RAG installer and manifest, training/testing prompts and data, baseline and candidate evaluation results, regression results, pre-publish benchmark results and graphs, `AGENTS.md`, model card, license, and LFS attributes. The chosen model name and input checkpoint are recorded in the model card and package manifest. The package uses the AGENTS policy snapshot stored with the run. The base checkpoint and credentials are not included.

Hugging Face publication includes speed measurements for three phases: the first baseline test, the AGENTS/RAG test, and the LoRA regression test. WikiTron records wall-clock duration around each model completion and API completion-token usage when available. The model card, `evaluation.json`, and `package-manifest.json` contain prompt counts, mean and median seconds per prompt, and tokens/second. AGENTS/RAG and LoRA durations include retrieval time, with retrieval-only means stored separately. Older runs without timing columns are published with `not_measured` phases.
