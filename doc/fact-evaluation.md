# Fact evaluation in WikiTron

## Goal

WikiTron should question factual claims before presenting them as facts. The aim is not to verify every token, but to verify every atomic claim that enters the answer.

## Verification loop

```text
draft → extract atomic claims → batch RAG lookup → verify → revise → answer
```

Each claim receives a compact record:

- `CLAIM`: the atomic fact
- `EVIDENCE`: source and relevant quote
- `VERDICT`: `SUPPORTED`, `CONTRADICTED`, or `UNKNOWN`

Example:

```text
CLAIM: WWII started in 1939.
TOOL_VERIFY: retrieve the World War II article.
EVAL: supported, with source and scope.
```

If the evidence supports only a narrower claim, the model must revise or qualify it.

## Development routes

These routes can be combined. GraphRAG Zero can be the retrieval layer inside the RAG + tools route.

| Route | Pluses | Minuses |
|---|---|---|
| `AGENTS.md` policy | No extra model; no generation latency; easy to version | Policy alone cannot verify facts; the model can still rationalize |
| LoRA fine-tuning | Teaches consistent claim/verdict formatting; no second model at inference | Needs labeled examples; does not add factual knowledge; may still hallucinate |
| RAG + deterministic tools | Fast; grounded in external evidence; exact checks; cacheable | Requires corpus and index engineering; retrieval and chunking errors are possible |
| Separate verifier model | Independent semantic check | Adds generation latency and cost; can share the generator's biases |
| GraphRAG Zero | Better associations and multi-hop retrieval; fits WikiTron | More indexing, storage, and engineering; graph quality depends on the corpus |

### RAG + deterministic tools

RAG retrieves candidate evidence from the local Wikipedia index. Deterministic tools then perform exact checks without another generative model:

- date parsing and range validation
- numeric comparison
- entity lookup and disambiguation
- citation and source-presence checks

The verifier returns `SUPPORTED`, `CONTRADICTED`, or `UNKNOWN`, and the generator revises unsupported claims.

## Recommended route

Use `AGENTS.md` for the policy, GraphRAG Zero for retrieval, and deterministic tools for exact checks. Keep verification in the main generation path; do not add a separate verifier model to the main path because it increases latency. Use LoRA only for consistent formatting if needed. The second evaluator model in the training workflow is offline and is not added to the main inference path. See [Training and validation design](training-validation.md) for dataset roles and final validation.

## Internal checking and CoT

Run the verifier pass internally before finalizing the answer. Keep detailed reasoning internal, but expose compact events such as `CLAIM → VERIFIED [source]` in the visible CoT. Do not rely on self-critique alone: external evidence is required for factual verification.
