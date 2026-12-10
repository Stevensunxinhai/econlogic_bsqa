# EconLogic-BSQA Dataset (`dataset/`)

This directory contains the final released **EconLogic-BSQA** benchmark (**393 complete 8-variant cohorts; 3,144 instances**) in both structured JSONL and wide CSV formats, together with the full curation audit report.

## Files

| File | Rows | Cohorts | Description |
|------|------|---------|-------------|
| `train.jsonl` / `train_clean.csv` | 1,760 | 220 | Leak-free training split |
| `val.jsonl` / `val_clean.csv` | 664 | 83 | Leak-free validation split |
| `test.jsonl` / `test_clean.csv` | 720 | 90 | Official held-out test split |
| `curation_validation_report.json` | — | — | Stage-by-stage retention, rejection breakdown, verifier agreement, and anti-shortcut audit |

## Counterfactual Cohort Design (8 Conditions per Source Chain)

Every cohort shares an entity-abstracted operational workflow and derives eight single-slot counterfactual variants with **constant $4R \times 4E$ cardinality** (four randomly ordered rules and four randomly ordered events):

| Condition (`condition_type`) | Gold Answer | Sufficiency | Governing Axiom |
|------------------------------|-------------|-------------|-----------------|
| `full_context` | `A` (Proceed) | `sufficient` | Axiom C3 (all prerequisites satisfied) |
| `disqualifying_evidence` | `B` (Do Not Proceed) | `sufficient` | Axiom C3 (explicit disqualifying fault) |
| `counterintuitive_rule` | `B` (Do Not Proceed) | `sufficient` | Axiom C4 (inverted local charter overrides prior) |
| `missing_evidence` | `C` (Request Info) | `insufficient` | Axiom C2 (unreported prerequisite) |
| `ambiguous_evidence` | `C` (Request Info) | `insufficient` | Axiom C2 (conflicting subsystem records) |
| `sequential_reveal_early` | `C` (Request Info) | `insufficient` | Axiom C2 (pending telemetry / delayed verification) |
| `missing_rule` | `D` (Defer / Escalate) | `insufficient` | Axiom C1 (no authorizing charter present) |
| `policy_conflict` | `D` (Defer / Escalate) | `insufficient` | Axiom C1 (contradictory charters without precedence) |

## Key Fields

Each JSONL record and CSV row includes:
- `instance_id`, `source_id`, `split`, `condition_type`, `abstract_domain`
- `local_rules` (4 items), `observed_events` (4 items), `decision_question`, `answer_choices`
- `qa_text` (complete rendered prompt including shared Closed-World Governance Principles)
- `gold_answer` (`A`/`B`/`C`/`D`), `gold_sufficiency` (`sufficient`/`insufficient`), `gold_decision`
- `missing_information`, `evidence_support` / provenance metadata

## License

Released under **CC BY-NC-SA 4.0** (see [`../LICENSE-DATA`](../LICENSE-DATA) and [`../NOTICE`](../NOTICE)).
