# Why external retrieval? LLM fact memorization

A supporting argument for WikiTron is research showing that storing facts in LLM parameters can require substantial model capacity.

## Source

**Scaling Laws for Fact Memorization of Large Language Models** — Xingyu Lu et al., 2024.  
https://arxiv.org/abs/2406.15720

The paper finds that LLM fact-knowledge capacity scales linearly with model size and estimates that memorizing all Wikidata facts would require about 1000B non-embedding parameters for 100 epochs. It also finds LLMs inefficient at memorizing redundant facts and suggests non-parametric methods such as RAG.

## Relevance to WikiTron

WikiTron uses a local Wikipedia vector index to supply facts externally instead of requiring the model to memorize the entire corpus. This is a supporting argument, not proof that every LLM is bloated.
