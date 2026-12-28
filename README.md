# WikiTron

A harness, LoRA, or similar addition to Nemotron that would let it look up facts in a vector-based RAG index of Wikipedia.

## External dependencies

WikiTron has no third-party Python runtime dependencies. It requires the following external tools, services, and data:

- **Python build environment:** [pyenv](https://github.com/pyenv/pyenv), [pyenv-virtualenv](https://github.com/pyenv/pyenv-virtualenv), Python 3.12.12, and the Ubuntu development packages listed below.
- **Python packaging:** `setuptools>=68` when installing the package with pip; the application itself has no third-party runtime dependencies.
- **Trainer build:** Git, CMake, a C/C++ compiler, and the pinned `vendor/llama-tq` submodule.
- **Vulkan trainer:** a Vulkan driver/runtime and Ubuntu packages `libvulkan-dev`, `spirv-headers`, `glslang-tools`, and `glslc`.
- **Runtime services and data:** a GGUF model checkpoint, OpenAI-compatible chat endpoints for the trainee and verifier, a vector-RAG HTTP endpoint, and optionally an external verifier command. These are not needed for the unit tests.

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
```

Run the tests with `pyenv exec python -m unittest discover -s tests -v`.

## Training application

The application uses only the Python standard library at runtime. Copy `config.example.toml` to `config.toml` and adjust the model endpoints, model IDs, dataset sizes, and paths. The configuration covers the trainee, a separate verifier, vector-RAG retrieval, and trainer resource limits. Set `verifier_command` to use an external verifier command instead of the verifier chat model.

Initialize the pinned trainer submodule and build it from the repository root. Vulkan can be disabled for a CPU-only build; set `training.resources.gpu_layers = 0` in that case.

```bash
git submodule update --init --recursive
cmake -S vendor/llama-tq -B vendor/llama-tq/build -DGGML_CUDA=OFF -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build vendor/llama-tq/build -j2 --target llama-finetune
```

The chat endpoints must implement OpenAI-compatible chat completions. The retriever accepts `{"query": "...", "limit": 3}` and returns either a JSON list or `{"results": [...]}`. A verifier returns JSON with boolean `correct`, `rag_used`, and `evidence_supported` fields and an optional string `reason`.

Generate the regression, training, and held-out validation sets, train, and evaluate sequentially:

```bash
pyenv exec python -m wikitron --config config.toml generate
pyenv exec python -m wikitron --config config.toml train
pyenv exec python -m wikitron --config config.toml evaluate --input data/final_validation.jsonl
```

Use `run` to perform all three steps in one invocation. Tests use fake clients and commands; they do not require model inference or a running RAG service. Generated datasets, adapters, evaluation results, local configuration, and downloaded environments are ignored by Git.

Inspired by Microsoft's smarter RAG product and similar approaches to token embeddings, WikiTron would combine Nemotron with a local copy of Wikipedia and package the result as a single model—one that looks things up obsessively and might beat Claude.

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
