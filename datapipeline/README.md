# Four-Stage Neuro-Symbolic Compilation Pipeline (`datapipeline/`)

This directory contains the end-to-end curation pipeline that transforms raw **EconLogicQA** event-ordering chains (`650` chains: `390` Train / `130` Val / `130` Test) into the released **EconLogic-BSQA** benchmark (`393` complete cohorts / `3,144` instances).

## Files

| File | Description |
|------|-------------|
| `curate_bsqa_v2.py` | Complete four-stage neuro-symbolic compiler, deterministic anti-shortcut validator, and cross-family blind 8/8 verification gate. |
| `_gateway_http.py` | Thread-safe OpenAI-compatible HTTP client supporting OpenAI, Alibaba DashScope, DeepSeek, and Vercel AI Gateway endpoints with exponential backoff. |
| `requirements.txt` | Minimal Python dependencies (`openai`, `python-dotenv`, `tqdm`). |

## Pipeline Stages

1. **Stage 1 — Causal Process Screening (`GPT-6.2-Astra*`):** Filters `650` raw EconLogicQA chains to `460` actionable operational, commercial, financial, logistics, or regulatory workflows (`190` non-operational chains excluded).
2. **Stage 2 — Entity Abstraction & $4R \times 4E$ Compiler (`GPT-6.2-Astra*` + Deterministic Python Compiler):** Replaces real-world entities with neutral institutional designators and expands each chain into an 8-variant counterfactual cohort (`460` cohorts / `3,680` items) with constant four-rule, four-event cardinality and shuffled display ordering.
3. **Stage 3 — Deterministic Anti-Shortcut Gate:** Enforces zero residual source proper-noun stems ($\ge 5$ chars), strict confinement of explicit authorization modals to the threshold rule, absence of precedence overrides in `policy_conflict`, and exact $4R \times 4E$ formatting (`44` cohorts excluded $\to$ `416` cohorts / `3,328` items).
4. **Stage 4 — Cross-Family Blind 8/8 Verification Gate (`Kimi-K3.1-Pro` $\times$ `GLM-5.3*`):** Solves all `3,328` candidate prompts blind and retains only cohorts where both independent verifiers unanimously match the symbolic gold label on all 8 variants (`23` partial cohorts excluded $\to$ **`393` cohorts / `3,144` items**).

*\*All generator and verifier models in Stages 1–2 and Stage 4 are strictly disjoint from the 15 evaluated systems.*

## Usage

1. Obtain original EconLogicQA `train.csv`, `val.csv`, `test.csv` from the original authors and place them in `econ_logic_qa/` at the repository root.
2. Copy `.env.example` to `.env` at the repository root and configure provider credentials.
3. Run:

```bash
pip install -r datapipeline/requirements.txt
python datapipeline/curate_bsqa_v2.py --curate-v3
```

Outputs are written by default to `dataset/` (`train/val/test.jsonl`, `*_clean.csv`, and `curation_validation_report.json`).
