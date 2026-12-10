# Diagnostic Analysis, Aggregated Results & Figure Generation (`analysis/`)

This directory contains all statistical diagnostic scripts, aggregated 15-system evaluation artifacts (`160,344` scored evaluations), and the publication figure generator reproducing Figures 1–5 from the paper.

## Files

| File | Description |
|------|-------------|
| `analyze_ipm_revision.py` | Computes EM, 8-of-8 Cohort-EM, SJA, UCR, EDR, Signal Detection Theory ($d', c$ with Hautus log-linear correction), CAA, AMA, PPAI, structured grounding (`VDR`, `RCA`, `BAC`, `BUC`, `GKLR`), exact McNemar paired tests, 10,000-resample cohort-clustered bootstrap 95% CIs, and Selective Commitment Risk-Coverage / Expected Epistemic Utility ($\text{EEU}_\lambda$) curves. |
| `audit_new_dataset_post_eval.py` | Post-evaluation 15-system solve-rate histogram and inter-model error-overlap auditor (Fleiss' $\kappa$, pairwise Jaccard overlap). |
| `generate_ipm_figures.py` | Generates all 5 publication-grade figures (vector PDF + 300 DPI PNG) directly from `analysis/results/ipm_diagnostic_analysis_v3.json`. |
| `results/ipm_diagnostic_analysis_v3.json` | Complete aggregated diagnostic statistics across all 15 evaluated systems and 4 protocols (`160,344` scored predictions). |
| `results/tier2_discrimination_v3.json` | Capability-tier and per-condition Exact Match summary table. |
| `results/worked_example_v3_verified.json` | Verified held-out test-split worked cohort (`test-0`) and trace taxonomy artifacts. |
| `results/post_eval_15system_audit.json` | Full 15-system solve-count histogram across all `3,144` instances (`0/3,144` all-missed, Fleiss' $\kappa = 0.0869$, mean pairwise Jaccard `0.0482`). |

## Reproducing Publication Figures (No API Calls Needed)

```bash
python analysis/generate_ipm_figures.py
```

By default this reads `analysis/results/ipm_diagnostic_analysis_v3.json` and writes all five figures (`fig_pipeline`, `fig_sdt_plane`, `fig_condition_heatmap`, `fig_ppai_counterfactual`, `fig_risk_coverage`) as both `.pdf` and `.png` into `analysis/figures/`.

## Re-Running Full Diagnostics from Raw Evaluation Outputs

If you run new model evaluations into `evaluation/results/`:

```bash
python analysis/analyze_ipm_revision.py \
  --results-root evaluation/results \
  --csv-dir dataset \
  --out-json analysis/results/ipm_diagnostic_analysis_custom.json \
  --n-boot 10000
```
