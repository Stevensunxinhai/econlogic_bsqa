# Human Construct-Validity Audit (`human_eval/`)

Two-stage stratified human audit over **$N = 200$ items** ($25$ complete 8-variant cohorts; $25$ items per condition) linking directly to `dataset/{train,val,test}.jsonl` via `instance_id`.

## Files

| File | Scope | Description |
|------|-------|-------------|
| `stageA_report.json` | Stage A ($N=200$) | Unassisted single-pass blind review metrics (R1/R2 EM, Cohen's $\kappa$, Gwet's $\text{AC1}$, inter-annotator agreement) overall and per condition. |
| `stageA_annotations.csv` | Stage A ($N=200$) | Item-level Stage A blind choices (`R1`, `R2`), agreement, flags, and symbolic gold labels. |
| `stageB_report.json` | Stage B ($85$ reviewed / $200$ total) | Trace-assisted adjudication & construct-validity metrics (Adjudicated EM, 95% CI, $\text{CVR}_{\text{item}}$, $\min_c\text{CVR}_c$, $\text{CVR}_{\text{cohort}}$), per-condition breakdown, and the 6 conservatively flagged defect items. |
| `stageB_adjudication.csv` | Stage B ($85$ items) | Item-level adjudication decisions, `C1–C4` error attributions (`human_oversight_slip` vs. `construct_defect`), and 15-system solve counts. |

## Summary Metrics

| Stage | Key Metric | Result |
|-------|------------|--------|
| **Stage A** (Unassisted Blind Review) | Reviewer 1 / Reviewer 2 Exact Match | `78.0%` ($\kappa=0.6958$) / `69.0%` ($\kappa=0.5679$) |
| **Stage A** (Unassisted Blind Review) | Inter-Annotator Agreement / At-Least-One-Correct | `61.5%` ($\kappa=0.4658$) / `89.5%` |
| **Stage B** (Trace-Assisted Adjudication) | Adjudicated Exact Match with Symbolic Gold | `95.5%` (95% CI `[92.5%, 98.5%]`; $\kappa=0.9377$) |
| **Stage B** (Construct Validity) | Item CVR / Min-Condition CVR / Cohort CVR | `97.0%` (`194/200`) / `92.0%` / `80.0%` (`20/25`) |
| **Stage B** (Error Attribution) | Working-Memory Slips / Conservative Defect Flags | `79 / 85` (`92.9%`) / `6 / 200` (`3.0%`) |
