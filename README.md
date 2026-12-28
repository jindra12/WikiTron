# WikiTron

A harness, LoRA, or similar addition to Nemotron that would let it look up facts in a vector-based RAG index of Wikipedia.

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
