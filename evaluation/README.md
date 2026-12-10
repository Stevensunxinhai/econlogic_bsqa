# Multi-Paradigm Evaluation Harness (`evaluation/`)

This directory provides unified, reproducible evaluation harnesses for both **autoregressive LLMs** (across four matched experimental protocols) and **native typed probabilistic decision models**.

## Files

| File | Description |
|------|-------------|
| `evaluate_bsqa_v2.py` | Evaluates autoregressive LLMs across all `3,144` instances under 4 matched protocols (`zero_shot`, `belief_driven`, `prior_only_control`, `zero_shot_permuted`) at deterministic $T=0$. |
| `evaluate_jev_decisions.ts` | Evaluates native typed probabilistic decision models (`typesafe-ai/jev-1.14.0`, `parallel/parallel-decisions-fast`, `microsoft/decision-1.1`) via the Vercel AI SDK `experimental_decide` API. |
| `_gateway_http.py` | Shared multi-provider HTTP client supporting native OpenAI, Alibaba DashScope, DeepSeek, and Vercel AI Gateway routes. |
| `requirements.txt` | Python dependencies for `evaluate_bsqa_v2.py`. |

## Four Matched LLM Protocols

1. `zero_shot`: Closed-world commitment prompt requesting canonical answer letter (`Final answer: [A-D]`).
2. `belief_driven`: Structured JSON elicitation logging cited rules, cited events, missing information, external-assumption flags, sufficiency judgment, verbalized belief probabilities over $\{A,B,C,D\}$, and final action (enables scoring `VDR`, `RCA`, `BAC`, `BUC`, `GKLR`, and verbalized calibration).
3. `prior_only_control`: Strips the Closed-World Governance Principles and Local Business Rules block to isolate parametric prior preference ($\alpha = 1$).
4. `zero_shot_permuted`: Applies the fixed-point-free cyclic derangement $(A \mapsto C, B \mapsto A, C \mapsto D, D \mapsto B)$ to option labels and maps responses back to canonical semantics.

## Usage

### Autoregressive LLMs (Python)

```bash
pip install -r evaluation/requirements.txt
python evaluation/evaluate_bsqa_v2.py \
  --models openai:gpt-6.2-sol \
  --protocols zero_shot belief_driven prior_only_control zero_shot_permuted \
  --splits train val test \
  --data-dir dataset \
  --results-dir evaluation/results
```

### Native Typed Probabilistic Decision Models (TypeScript / Node.js)

```bash
npm install
npm run eval:decision -- --models=typesafe-ai/jev-1.14.0 --splits=train,val,test
npm run eval:decision -- --models=parallel/parallel-decisions-fast --splits=train,val,test
npm run eval:decision -- --models=microsoft/decision-1.1 --splits=train,val,test
```
