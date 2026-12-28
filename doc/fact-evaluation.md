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

| Route | Approach | Cost | Best for | Main tradeoff |
|---|---|---|---|---|
| Prompt-only self-check | The model critiques its own draft | Low | Prototypes | No external evidence guarantee |
| RAG + deterministic tools | Retrieve evidence and run exact checks | Medium | Recommended MVP | Requires corpus and index engineering |
| Separate verifier model | An independent model checks the claims | Higher | High-stakes answers | More latency and cost |
| GraphRAG Zero | Verify through entity and topic relationships | Highest | Multi-hop questions | More complex indexing and retrieval |

## Recommended route

Start with **RAG + deterministic tools**. Use exact checks for dates, numbers, and names, and RAG for semantic claims. Add a separate verifier model only for high-stakes claims. Introduce GraphRAG Zero when relationship and multi-hop questions need it.

## Internal checking and CoT

Run the verifier pass internally before finalizing the answer. Keep detailed reasoning internal, but expose compact events such as `CLAIM → VERIFIED [source]` in the visible CoT. Do not rely on self-critique alone: external evidence is required for factual verification.
