# EconLogic-BSQA

**EconLogic-BSQA** (**Econ**omic **Logic** — **B**elief-**S**ufficiency **Q**uestion **A**nswering) is a closed-world counterfactual benchmark for evaluating whether **large language models (LLMs)** and **native typed probabilistic decision models** commit to operational actions *only when local evidence and policy rules deductively license commitment*, and otherwise abstain appropriately (request information vs. defer/escalate) without leaking parametric priors.

Derived from **EconLogicQA** (Quan & Liu, EMNLP Findings 2024) via a four-stage neuro-symbolic compilation and cross-family blind verification pipeline, this release comprises **393 complete 8-variant counterfactual cohorts (3,144 instances)** under constant **$4R \times 4E$** cardinality ($I(|R|, |E|; Y) = 0$ bits), with **100.0% cross-family blind entailment agreement** and a two-stage stratified **human construct-validity audit** ($N = 200$; $\text{CVR}_{\text{item}} = 97.0\%$).

> **Lineage notice:** EconLogic-BSQA is an independent derivative benchmark constructed from EconLogicQA. The name indicates dataset lineage and task transformation and does not imply affiliation with, sponsorship by, or endorsement from the original EconLogicQA authors.

---

## Repository Structure

| Directory | Contents |
|-----------|----------|
| [`dataset/`](dataset/) | Released benchmark splits (`train`, `val`, `test` in both `.jsonl` and `_clean.csv`, totaling 393 cohorts / 3,144 instances) plus `curation_validation_report.json`. |
| [`human_eval/`](human_eval/) | Stage-separated two-stage human construct-validity audit reports and item-level tables (`stageA_report.json`, `stageA_annotations.csv`, `stageB_report.json`, `stageB_adjudication.csv`). |
| [`datapipeline/`](datapipeline/) | Four-stage neuro-symbolic curation pipeline (`curate_bsqa_v2.py`): screening, entity abstraction & $4R \times 4E$ compilation, deterministic anti-shortcut gate, and blind 8/8 verifier gate. |
| [`evaluation/`](evaluation/) | Multi-paradigm evaluation harness for autoregressive LLMs across 4 matched protocols (`evaluate_bsqa_v2.py`) and native typed probabilistic decision models (`evaluate_jev_decisions.ts`). |
| [`analysis/`](analysis/) | Psychometric Signal Detection Theory ($d', c$), PPAI, grounding metrics, selective risk-coverage analyzer (`analyze_ipm_revision.py`), aggregated 15-system results (`160,344` evaluations), and publication figure generator (`generate_ipm_figures.py`). |

---

## Benchmark Summary

- **Total size:** `393` complete cohorts $\times$ `8` single-slot counterfactual conditions = **`3,144` instances**
- **Leak-free cohort splits:** `220` Train (`1,760` items) / `83` Validation (`664` items) / `90` Held-Out Test (`720` items)
- **Constant cardinality:** Every item presents exactly `4` randomly ordered local rules (`R1–R4`) and `4` randomly ordered observed events (`E1–E4`); $I(|R|, |E|; Y) = 0$ bits.
- **Label distribution:**
  - **Sufficient (`37.5%`, 1,179 items):** `A` Proceed (`12.5%`, 393) · `B` Do Not Proceed (`25.0%`, 786)
  - **Insufficient (`62.5%`, 1,965 items):** `C` Request More Information (`37.5%`, 1,179) · `D` Defer / Escalate (`25.0%`, 786)
- **Independent verification:**
  - **Stage 4 Blind 8/8 Gate** (Kimi-K3.1-Pro $\times$ GLM-5.3, disjoint from all 15 evaluated systems): `99.55%` pre-filter match ($\kappa = 0.9937$); `100.0%` post-gate unanimous agreement (`3,144 / 3,144`; $\kappa = \text{AC1} = \alpha = 1.000$).
  - **Two-Stage Human Audit** ($N = 200$, 25 complete cohorts): `95.5%` adjudicated exact match ($\kappa = 0.9377$); `97.0%` item-level construct validity ($\text{min}_c\text{CVR}_c = 92.0\%$).
  - **15-System Post-Evaluation Audit:** `0 / 3,144` items missed by all systems (minimum solve count `5/15`; `99.14%` solved by $\ge 10/15$ systems).

---

## Quick Start

### 1. Environment Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # Fill in only the provider keys you need; never commit .env
```

For native typed probabilistic decision endpoints (Vercel AI SDK):
```bash
npm install
```

### 2. Reproduce Publication Figures (No API Calls Needed)

```bash
# Regenerate all 5 publication figures (PDF + 300 DPI PNG) from aggregated 15-system results
python analysis/generate_ipm_figures.py
```

### 3. Run Evaluation on Released Splits

```bash
# Autoregressive LLM evaluation across all 4 matched protocols
python evaluation/evaluate_bsqa_v2.py \
  --models openai:gpt-5.4-2026-03-05 \
  --protocols zero_shot belief_driven prior_only_control zero_shot_permuted \
  --splits train val test

# Native typed probabilistic decision model evaluation
npm run eval:decision -- --models=typesafe-ai/jev-1.14.0 --splits=train,val,test
```

### 4. Regenerate the Benchmark from Raw EconLogicQA (Optional)

Obtain the original EconLogicQA splits (`train.csv`, `val.csv`, `test.csv`) under their original license, place them under `econ_logic_qa/`, and run:

```bash
python datapipeline/curate_bsqa_v2.py --curate-v3
```

---

## License & Provenance

This repository maintains a strict separation between software and benchmark data licenses:

- **Software & Code (`Apache-2.0`):** All Python/TypeScript scripts, pipelines, evaluation harnesses, and analysis utilities are licensed under the **Apache License 2.0**. See [`LICENSE`](LICENSE).
- **Benchmark Dataset & Data Artifacts (`CC BY-NC-SA 4.0`):** All files under `dataset/`, `human_eval/` (derived benchmark items and annotations), and `analysis/results/` derived from EconLogicQA are licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**. See [`LICENSE-DATA`](LICENSE-DATA) and [`NOTICE`](NOTICE).

---

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff) (compatible with GitHub's *Cite this repository* button). If you use EconLogic-BSQA, its human audit reports, or the evaluation suite in your research, please cite both our work and the original **EconLogicQA** source dataset:

```bibtex
@misc{sun2026econlogicbsqa,
  author       = {Sun, Xinhai and Negri, Elisa},
  title        = {EconLogic-BSQA: Benchmarking Closed-World Belief Sufficiency and Decision Commitment in LLMs and Probabilistic Decision Models},
  year         = {2026},
  howpublished = {\url{https://github.com/Stevensunxinhai/econlogic_bsqa}}
}

@inproceedings{quan2024econlogicqa,
  title     = {{EconLogicQA}: A Question-Answering Benchmark for Evaluating Large Language Models in Economic Sequential Reasoning},
  author    = {Quan, Yinzhu and Liu, Zefang},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2024},
  pages     = {2273--2282},
  year      = {2024},
  publisher = {Association for Computational Linguistics}
}
```
