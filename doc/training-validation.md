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

The main `main-train` workflow treats the validator only as an OpenAI-compatible chat-completions endpoint. WikiTron sends ordinary chat requests and does not implement or assume a particular validator search provider or tool schema. The validator deployment should provide web search and Wikipedia RAG capabilities for dataset generation and grading; these are documentation requirements, not code dependencies. Its system prompt requires online verification from a reputable source (preferably Wikipedia-like), forbids unverified test questions, and requires the validator to stop when internet access is unavailable. The validator's initial connection check remains a separate exact-`Hello` test.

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
