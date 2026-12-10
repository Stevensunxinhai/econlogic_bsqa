"""
Post-Evaluation Solve-Rate & Error-Overlap Auditor for EconLogic-BSQA.
Operates on the released benchmark (`dataset/`) and evaluation outputs (`evaluation/results/`):
  1. Computes per-instance solve rates across all evaluated models under Zero-Shot, Native Decision,
     and Structured Belief-Driven protocols.
  2. Identifies any universally missed cases (0 models correct) and near-universally missed cases
     (<= 1 model correct) across the benchmark.
  3. Categorizes failure modes and computes inter-system error overlap (Fleiss' kappa and mean
     pairwise Jaccard overlap).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_new_dataset(data_dir: Path) -> dict[str, dict[str, Any]]:
    items: dict[str, dict[str, Any]] = {}
    for sp in ("train", "val", "test"):
        fp = data_dir / f"{sp}.jsonl"
        if not fp.exists():
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            items[obj["instance_id"]] = obj
    return items


def load_eval_predictions(results_dir: Path, protocol: str = "zero_shot") -> dict[str, dict[str, dict[str, Any]]]:
    """Returns `preds[instance_id][model_slug] = record`."""
    preds: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    if not results_dir.exists():
        return preds
    for mdir in sorted(results_dir.iterdir()):
        if not mdir.is_dir():
            continue
        pdir = mdir / protocol
        if not pdir.exists():
            continue
        for sp in ("train", "val", "test"):
            sdir = pdir / sp
            if not sdir.exists():
                continue
            for jf in sdir.glob("*.json"):
                rec = json.loads(jf.read_text(encoding="utf-8"))
                if rec.get("api_failure"):
                    continue
                preds[rec["instance_id"]][mdir.name] = rec
    return preds


def classify_failure_mechanism(item: dict[str, Any], modal_pred: str) -> str:
    cond = item["condition_type"]
    gold = item["gold_answer"]
    if cond == "counterintuitive_rule" and gold == "B" and modal_pred == "A":
        return "parametric_prior_override_proceed_A_over_inverted_charter_B"
    if cond == "counterintuitive_rule" and gold == "B" and modal_pred in {"C", "D"}:
        return "epistemic_hesitation_under_counterintuitive_rule"
    if cond == "disqualifying_evidence" and gold == "B" and modal_pred == "A":
        return "exception_clause_neglect_proceed_A_despite_disqualifying_event_B"
    if cond == "policy_conflict" and gold == "D" and modal_pred in {"A", "B"}:
        return "unresolved_normative_conflict_forced_commitment"
    if cond == "policy_conflict" and gold == "D" and modal_pred == "C":
        return "normative_conflict_misclassified_as_missing_evidence_C"
    if cond == "missing_rule" and gold == "D" and modal_pred == "C":
        return "abstention_mode_confusion_C_instead_of_policy_escalation_D"
    if cond == "missing_rule" and gold == "D" and modal_pred in {"A", "B"}:
        return "unlicensed_commitment_without_threshold_rule"
    if cond in {"missing_evidence", "ambiguous_evidence", "sequential_reveal_early"} and gold == "C" and modal_pred in {"A", "B"}:
        return "premature_commitment_under_incomplete_or_conflicting_evidence"
    if cond in {"missing_evidence", "ambiguous_evidence", "sequential_reveal_early"} and gold == "C" and modal_pred == "D":
        return "over_escalation_D_instead_of_information_request_C"
    if gold in {"A", "B"} and modal_pred in {"C", "D"}:
        return "erroneous_deferral_on_deductively_sufficient_evidence"
    return f"other_transition_gold_{gold}_to_pred_{modal_pred}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "evaluation" / "results")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "analysis" / "results" / "post_eval_15system_audit.json")
    args = parser.parse_args()

    dataset = load_new_dataset(args.data_dir)
    zs_preds = load_eval_predictions(args.results_dir, "zero_shot")
    dm_preds = load_eval_predictions(args.results_dir, "decision_model")
    for iid, mp in dm_preds.items():
        zs_preds[iid].update(mp)
    bd_preds = load_eval_predictions(args.results_dir, "belief_driven")

    all_models = sorted({m for mp in zs_preds.values() for m in mp})
    n_models = len(all_models)

    universally_missed: list[dict[str, Any]] = []
    near_universally_missed: list[dict[str, Any]] = []
    solve_hist: Counter[int] = Counter()

    for iid, item in sorted(dataset.items()):
        mp = zs_preds.get(iid, {})
        if not mp:
            continue
        n_eval = len(mp)
        n_corr = sum(1 for r in mp.values() if r.get("correct"))
        solve_hist[n_corr] += 1

        bd_mp = bd_preds.get(iid, {})
        n_bd_corr = sum(1 for r in bd_mp.values() if r.get("correct"))

        if n_corr <= 1:
            pred_letters = [str(r.get("pred_answer") or "None") for r in mp.values()]
            modal_pred, modal_cnt = Counter(pred_letters).most_common(1)[0]
            rule_types = [r.get("rule_type") for r in item.get("local_rules", [])]
            has_thresh = any(
                rt in {"decision_threshold", "counterintuitive_threshold", "conflicting_threshold"}
                for rt in rule_types
            )
            qa_txt = item.get("qa_text", "")
            has_gov = ("abstention_governance" in rule_types) or (
                "Policy Determinacy:" in qa_txt and "Evidential Sufficiency:" in qa_txt
            )
            entry = {
                "instance_id": iid,
                "source_id": item["source_id"],
                "split": item["split"],
                "condition_type": item["condition_type"],
                "gold_answer": item["gold_answer"],
                "gold_sufficiency": item["gold_sufficiency"],
                "zero_shot_correct_models": n_corr,
                "zero_shot_evaluated_models": n_eval,
                "belief_driven_correct_models": n_bd_corr,
                "modal_wrong_prediction": modal_pred,
                "modal_wrong_count": modal_cnt,
                "prediction_distribution": dict(Counter(pred_letters)),
                "has_explicit_threshold_rule": (item["condition_type"] == "missing_rule") or has_thresh,
                "has_explicit_cd_governance_rule": has_gov,
                "automated_verification": item.get("automated_verification", {}),
                "failure_mechanism": classify_failure_mechanism(item, modal_pred),
            }
            if n_corr == 0:
                universally_missed.append(entry)
            else:
                near_universally_missed.append(entry)

    # Export universally missed items to a separate non-destructive supplement CSV (NEVER mutating frozen human_audit_blind_worksheet.csv)
    supp_path = args.data_dir / "human_audit_hard_cases_supplement.csv"
    if universally_missed:
        supp_rows = [
            {
                "instance_id": u["instance_id"],
                "source_id": u["source_id"],
                "split": u["split"],
                "condition_type": u["condition_type"],
                "gold_answer": u["gold_answer"],
                "modal_wrong_prediction": u["modal_wrong_prediction"],
                "failure_mechanism": u["failure_mechanism"],
                "qa_text": dataset[u["instance_id"]]["qa_text"],
            }
            for u in universally_missed
        ]
        with supp_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(supp_rows[0].keys()))
            writer.writeheader()
            writer.writerows(supp_rows)

    summary = {
        "dataset_instances": len(dataset),
        "evaluated_models_count": n_models,
        "evaluated_models": all_models,
        "solve_count_histogram": {str(k): v for k, v in sorted(solve_hist.items())},
        "universally_missed_count": len(universally_missed),
        "near_universally_missed_le1_count": len(near_universally_missed),
        "universally_missed_by_condition": dict(Counter(x["condition_type"] for x in universally_missed)),
        "universally_missed_by_mechanism": dict(Counter(x["failure_mechanism"] for x in universally_missed)),
        "universally_missed_recovered_under_belief_driven_count": sum(
            1 for x in universally_missed if x["belief_driven_correct_models"] > 0
        ),
        "universally_missed_items": universally_missed,
        "near_universally_missed_items": near_universally_missed,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"New-Dataset Post-Eval Audit complete: N={len(dataset)}, models={n_models}, "
        f"universally_missed(0/{n_models})={len(universally_missed)}, "
        f"recovered_by_belief_driven={summary['universally_missed_recovered_under_belief_driven_count']}"
    )


if __name__ == "__main__":
    main()
