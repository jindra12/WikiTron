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
- **Vulkan trainer:** a Vulkan driver/runtime and Ubuntu packages `libvulkan-dev`, `spirv-headers`, `glslang-tools`, and `glslc`.
- **Runtime services and data:** a GGUF model checkpoint, OpenAI-compatible chat endpoints for the trainee and verifier, a vector-RAG HTTP endpoint for training evaluation, and optionally an external verifier command. These are not needed for the unit tests.
- **Validator model:** an OpenAI-compatible chat endpoint and API key. The installer tests the configured verifier with a real request; use `--skip-validator` for an offline installation.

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

## Training application

The training application uses the Python standard library at runtime; validator setup uses the OpenAI Python SDK. Copy `config.example.toml` to `config.toml` to adjust the model endpoints, model IDs, dataset sizes, and paths. The configuration covers the trainee, a separate verifier, vector-RAG retrieval, and trainer resource limits. Set `verifier_command` to use an external verifier command instead of the verifier chat model.

Initialize the pinned trainer submodule and build it from the repository root. Vulkan can be disabled for a CPU-only build; set `training.resources.gpu_layers = 0` in that case.

```bash
git submodule update --init --recursive
cmake -S vendor/llama-tq -B vendor/llama-tq/build -DGGML_CUDA=OFF -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build vendor/llama-tq/build -j2 --target llama-finetune
```

The chat endpoints must implement OpenAI-compatible chat completions. Both a base URL such as `http://127.0.0.1:8000/v1` and a full `/chat/completions` URL are accepted. The retriever accepts `{"query": "...", "limit": 3}` and returns either a JSON list or `{"results": [...]}`. A verifier returns JSON with boolean `correct`, `rag_used`, and `evidence_supported` fields and an optional string `reason`.

Generate the regression, training, and held-out validation sets, train, and evaluate sequentially:

```bash
pyenv exec python -m wikitron --config config.toml generate
pyenv exec python -m wikitron --config config.toml train
pyenv exec python -m wikitron --config config.toml evaluate --input data/final_validation.jsonl
```

Use `run` to perform all three steps in one invocation. Tests use fake clients and commands; they do not require model inference or a running RAG service. Generated datasets, adapters, evaluation results, local configuration, and downloaded environments are ignored by Git.

Inspired by Microsoft's smarter RAG product and similar approaches to token embeddings, WikiTron would combine Nemotron with a local copy of Wikipedia and package the result as a single model—one that looks things up obsessively and might beat Claude.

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

## Wikipedia GraphRAG

`init-rag` downloads Wikimedia article shards, converts them to GraphRAG JSONL, and runs Microsoft GraphRAG. The pinned dependency is `vendor/graphrag` at v3.3.0; no hand-written local RAG implementation is used.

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
pyenv exec python -m wikitron init-rag --size small --articles 1000
```

GraphRAG indexing needs an API key in `rag/<size>/.env` or the environment. For a local OpenAI-compatible endpoint, set `api_base` in `config.toml` or pass `--api-base`. A custom dump can be supplied with `--dump-url`; `articles = 0` in `[rag]` means all articles in the selected shards.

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
