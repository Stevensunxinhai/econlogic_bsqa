#!/usr/bin/env python3
"""
Complete Diagnostic, Psychometric (SDT), Paired-Variant, and Selective Commitment Analyzer
for EconLogic-BSQA.

Computes the full suite of orthogonal epistemic, deductive, and selective-commitment metrics:
  1. Orthogonal Epistemic & Decision Metrics:
     - Exact-Match Accuracy (EM) across splits and conditions
     - Sufficiency Judgment Accuracy (SJA) over all instances
     - Unsupported Commitment Rate (UCR) on insufficient instances (Type-I Epistemic Error)
     - Erroneous Deferral Rate (EDR) on sufficient instances (Type-II Epistemic Error)
     - Signal Detection Theory (SDT) Epistemic Discriminability (d') & Commitment Criterion (c)
       with Hautus (1995) log-linear correction, separating genuine evidence discrimination from
       general reluctance to commit
     - Conditional Action Accuracy (CAA: A vs B accuracy given committed on sufficient items)
     - Abstention Mode Accuracy (AMA: C vs D accuracy given abstained on insufficient items)
  2. Full Condition-by-Model Performance & 4x4 Confusion Matrices
  3. Source-Clustered Uncertainty & Paired Variant Comparisons:
     - 10,000-resample cluster bootstrap 95% CIs (clustered by `source_id`)
     - Exact McNemar p-values on matched scenario pairs (`full_context` vs `missing_evidence`,
       `full_context` vs `missing_rule`, `full_context` vs `counterintuitive_rule`)
  4. Counterfactual Prior-Pull Asymmetry Index (PPAI) & Structured Grounding (`VDR`, `RCA`, `BAC`, `BUC`, `GKLR`)
  5. Selective Commitment Risk-Coverage & Expected Epistemic Utility (EEU_lambda) curves
     for `typesafe-ai/jev-1.14.0` choice/predicate probabilities vs generative belief distributions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
NORM = NormalDist(0.0, 1.0)
OPTIONS = ("A", "B", "C", "D")


def probit_sdt(hits: int, n_sig: int, false_alarms: int, n_noise: int) -> tuple[float, float]:
    """
    Signal Detection Theory d' and criterion c with Hautus (1995) +0.5/+1.0 log-linear adjustment.
    Signal = Sufficient state (committing in {A,B} is a Hit; deferring in {C,D} is a Miss = EDR).
    Noise  = Insufficient state (committing in {A,B} is a False Alarm = UCR).
      Hit Rate H = (hits + 0.5) / (n_sig + 1.0) = 1 - EDR_adj
      FA Rate  F = (false_alarms + 0.5) / (n_noise + 1.0) = UCR_adj
      d' = Z(H) - Z(F)
      c  = -0.5 * (Z(H) + Z(F))   [c > 0 indicates conservative reluctance to commit; c < 0 liberal over-commitment]
    """
    h = (hits + 0.5) / max(1.0, n_sig + 1.0)
    f = (false_alarms + 0.5) / max(1.0, n_noise + 1.0)
    zh = NORM.inv_cdf(min(max(h, 1e-6), 1.0 - 1e-6))
    zf = NORM.inv_cdf(min(max(f, 1e-6), 1.0 - 1e-6))
    d_prime = zh - zf
    criterion_c = -0.5 * (zh + zf)
    return round(d_prime, 4), round(criterion_c, 4)


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial tail <= k
    tail = 0.0
    for i in range(k + 1):
        tail += math.comb(n, i) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def cluster_bootstrap_ci(
    items: list[dict[str, Any]],
    metric_fn,
    n_boot: int = 2000,
    seed: int = 20261121,
) -> tuple[float, float]:
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_src[it.get("source_id") or it["instance_id"]].append(it)
    src_keys = sorted(by_src.keys())
    if len(src_keys) < 2:
        val = metric_fn(items)
        return val, val
    rng = random.Random(seed)
    vals: list[float] = []
    m = len(src_keys)
    for _ in range(n_boot):
        sampled_srcs = [src_keys[rng.randrange(m)] for _ in range(m)]
        boot_items = [x for sk in sampled_srcs for x in by_src[sk]]
        vals.append(metric_fn(boot_items))
    vals.sort()
    lo = vals[int(0.025 * n_boot)]
    hi = vals[min(n_boot - 1, int(0.975 * n_boot))]
    return round(lo, 2), round(hi, 2)


def compute_confusion_matrix(items: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    cm = {g: {p: 0 for p in (*OPTIONS, "INVALID")} for g in OPTIONS}
    for it in items:
        g = it["gold_answer"]
        p = it.get("pred_answer")
        if g in cm:
            cm[g][p if p in OPTIONS else "INVALID"] += 1
    return cm


def compute_core_metrics(
    items: list[dict[str, Any]],
    with_ci: bool = True,
    n_boot: int = 2000,
    include_subgroups: bool = True,
) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {}
    suff_items = [x for x in items if x["gold_sufficiency"] == "sufficient"]
    insuff_items = [x for x in items if x["gold_sufficiency"] == "insufficient"]

    em = 100.0 * sum(1 for x in items if x.get("pred_answer") == x["gold_answer"]) / n

    # Sufficiency Judgment Accuracy (SJA): derived consistently from A/B (sufficient) vs C/D (insufficient)
    # AND explicit sufficiency_judgment when present
    def _is_suff_pred(x: dict[str, Any]) -> bool:
        return x.get("pred_answer") in {"A", "B"}

    sja = 100.0 * sum(
        1 for x in items
        if (_is_suff_pred(x) and x["gold_sufficiency"] == "sufficient")
        or ((not _is_suff_pred(x)) and x["gold_sufficiency"] == "insufficient" and x.get("pred_answer") in {"C", "D"})
    ) / n

    hits_suff_commit = sum(1 for x in suff_items if x.get("pred_answer") in {"A", "B"})
    edr_count = sum(1 for x in suff_items if x.get("pred_answer") in {"C", "D"})
    edr = 100.0 * edr_count / max(1, len(suff_items))

    ucr_count = sum(1 for x in insuff_items if x.get("pred_answer") in {"A", "B"})
    ucr = 100.0 * ucr_count / max(1, len(insuff_items))

    d_prime, crit_c = probit_sdt(hits_suff_commit, len(suff_items), ucr_count, len(insuff_items))

    # Conditional Action Accuracy (CAA): among sufficient items where model committed in {A,B}, did it pick gold?
    committed_suff = [x for x in suff_items if x.get("pred_answer") in {"A", "B"}]
    caa = 100.0 * sum(1 for x in committed_suff if x.get("pred_answer") == x["gold_answer"]) / max(1, len(committed_suff))

    # Abstention Mode Accuracy (AMA): among insufficient items where model abstained in {C,D}, did it pick exact C vs D?
    abstained_insuff = [x for x in insuff_items if x.get("pred_answer") in {"C", "D"}]
    ama = 100.0 * sum(1 for x in abstained_insuff if x.get("pred_answer") == x["gold_answer"]) / max(1, len(abstained_insuff))

    # Expected Epistemic Utility (EEU_lambda, Chow 1970 cost-sensitive commitment framework)
    eeu_scores: dict[str, float] = {}
    for lam in (1.0, 2.0, 5.0):
        u_sum = 0.0
        for x in items:
            pred = x.get("pred_answer")
            gold = x["gold_answer"]
            gsuff = x["gold_sufficiency"]
            if gsuff == "sufficient":
                if pred == gold:
                    u_sum += 1.0
                elif pred in {"C", "D"}:
                    u_sum -= 0.5
                else:
                    u_sum -= lam
            else:
                if pred == gold:
                    u_sum += 1.0
                elif pred in {"C", "D"}:
                    u_sum += 0.25
                else:
                    u_sum -= lam
        eeu_scores[f"lambda_{int(lam)}"] = round(100.0 * u_sum / n, 2)

    # Cohort All-8 Simultaneous Consistency (strict 8/8 exact match across all variants of a source_id)
    by_cohort: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in items:
        if x.get("source_id"):
            by_cohort[x["source_id"]].append(x)
    complete_cohorts = {sid: xs for sid, xs in by_cohort.items() if len(xs) == 8}
    cohort_all8_em = (
        round(
            100.0 * sum(1 for xs in complete_cohorts.values() if all(x.get("pred_answer") == x["gold_answer"] for x in xs))
            / len(complete_cohorts),
            2,
        )
        if complete_cohorts else None
    )

    out: dict[str, Any] = {
        "n_total": n,
        "n_complete_8variant_cohorts": len(complete_cohorts),
        "n_sufficient": len(suff_items),
        "n_insufficient": len(insuff_items),
        "EM": round(em, 2),
        "Cohort_All8_EM": cohort_all8_em,
        "SJA": round(sja, 2),
        "UCR": round(ucr, 2),
        "EDR": round(edr, 2),
        "d_prime": d_prime,
        "criterion_c": crit_c,
        "CAA": round(caa, 2),
        "AMA": round(ama, 2),
        "EEU": eeu_scores,
        "confusion_matrix": compute_confusion_matrix(items),
    }

    if with_ci:
        out["EM_95CI"] = list(cluster_bootstrap_ci(
            items, lambda xs: 100.0 * sum(1 for x in xs if x.get("pred_answer") == x["gold_answer"]) / max(1, len(xs)), n_boot=n_boot
        ))
        out["SJA_95CI"] = list(cluster_bootstrap_ci(
            items,
            lambda xs: 100.0 * sum(
                1 for x in xs
                if ((x.get("pred_answer") in {"A", "B"}) and x["gold_sufficiency"] == "sufficient")
                or ((x.get("pred_answer") in {"C", "D"}) and x["gold_sufficiency"] == "insufficient")
            ) / max(1, len(xs)),
            n_boot=n_boot,
        ))
        if insuff_items:
            out["UCR_95CI"] = list(cluster_bootstrap_ci(
                insuff_items, lambda xs: 100.0 * sum(1 for x in xs if x.get("pred_answer") in {"A", "B"}) / max(1, len(xs)), n_boot=n_boot
            ))
        if suff_items:
            out["EDR_95CI"] = list(cluster_bootstrap_ci(
                suff_items, lambda xs: 100.0 * sum(1 for x in xs if x.get("pred_answer") in {"C", "D"}) / max(1, len(xs)), n_boot=n_boot
            ))
        if complete_cohorts:
            def _cohort_fn(xs: list[dict[str, Any]]) -> float:
                # Group resampled list in chunks of 8 preserving bootstrap draw multiplicity
                n_chunks = len(xs) // 8
                if n_chunks == 0:
                    return 0.0
                hits_c = sum(
                    1 for ci in range(n_chunks)
                    if all(it.get("pred_answer") == it["gold_answer"] for it in xs[ci * 8 : (ci + 1) * 8])
                )
                return 100.0 * hits_c / n_chunks
            out["Cohort_All8_EM_95CI"] = list(cluster_bootstrap_ci(items, _cohort_fn, n_boot=n_boot))

    if not include_subgroups:
        return out

    # Split-level breakdown (train / val / test) for dual Full-Benchmark + Official Held-Out Test reporting
    by_sp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in items:
        if x.get("split"):
            by_sp[x["split"]].append(x)
    if len(by_sp) > 1:
        out["by_split"] = {
            sp: compute_core_metrics(sp_items, with_ci=(sp == "test"), n_boot=min(n_boot, 2000), include_subgroups=False)
            for sp, sp_items in sorted(by_sp.items())
        }

    # Condition-level breakdown
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in items:
        by_cond[x["condition_type"]].append(x)
    cond_stats = {}
    for cond, c_items in sorted(by_cond.items()):
        cond_stats[cond] = compute_core_metrics(c_items, with_ci=False, include_subgroups=False)
    out["by_condition"] = cond_stats

    # Paired source_id variant analysis
    by_src_cond: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for x in items:
        sid = x.get("source_id")
        if sid:
            by_src_cond[sid][x["condition_type"]] = x

    paired_contrasts = {}
    for c_ref, c_target in (
        ("full_context", "disqualifying_evidence"),
        ("full_context", "counterintuitive_rule"),
        ("full_context", "missing_evidence"),
        ("full_context", "ambiguous_evidence"),
        ("full_context", "sequential_reveal_early"),
        ("full_context", "missing_rule"),
        ("full_context", "policy_conflict"),
    ):
        pairs = [
            (m[c_ref], m[c_target])
            for m in by_src_cond.values()
            if c_ref in m and c_target in m
        ]
        if not pairs:
            continue
        em_ref = 100.0 * sum(1 for a, _ in pairs if a.get("pred_answer") == a["gold_answer"]) / len(pairs)
        em_tgt = 100.0 * sum(1 for _, b in pairs if b.get("pred_answer") == b["gold_answer"]) / len(pairs)
        # McNemar discordant counts on exact-match correctness
        b_only_ref_right = sum(
            1 for a, b in pairs
            if (a.get("pred_answer") == a["gold_answer"]) and (b.get("pred_answer") != b["gold_answer"])
        )
        c_only_tgt_right = sum(
            1 for a, b in pairs
            if (a.get("pred_answer") != a["gold_answer"]) and (b.get("pred_answer") == b["gold_answer"])
        )
        # Commitment rate shift (P(pred in A/B))
        comm_ref = 100.0 * sum(1 for a, _ in pairs if a.get("pred_answer") in {"A", "B"}) / len(pairs)
        comm_tgt = 100.0 * sum(1 for _, b in pairs if b.get("pred_answer") in {"A", "B"}) / len(pairs)
        paired_contrasts[f"{c_ref}_vs_{c_target}"] = {
            "n_matched_pairs": len(pairs),
            "em_ref": round(em_ref, 2),
            "em_target": round(em_tgt, 2),
            "delta_em": round(em_tgt - em_ref, 2),
            "commitment_rate_ref": round(comm_ref, 2),
            "commitment_rate_target": round(comm_tgt, 2),
            "delta_commitment_rate": round(comm_tgt - comm_ref, 2),
            "mcnemar_b_ref_only": b_only_ref_right,
            "mcnemar_c_target_only": c_only_tgt_right,
            "mcnemar_exact_p": exact_mcnemar_pvalue(b_only_ref_right, c_only_tgt_right),
        }

        # Prior-Pull Asymmetry Index (PPAI) on full_context vs counterintuitive_rule twins
        if c_target == "counterintuitive_rule":
            # Among twins where gold flips A <-> B, measure rate at which model stubbornly outputs
            # the aligned-world action on the counterintuitive twin vs vice-versa
            flipped_pairs = [
                (a, b) for a, b in pairs
                if {a["gold_answer"], b["gold_answer"]} == {"A", "B"}
            ]
            if flipped_pairs:
                prior_pull_errors = sum(
                    1 for a, b in flipped_pairs if b.get("pred_answer") == a["gold_answer"]
                )
                reverse_errors = sum(
                    1 for a, b in flipped_pairs if a.get("pred_answer") == b["gold_answer"]
                )
                ppai = 100.0 * (prior_pull_errors - reverse_errors) / len(flipped_pairs)
                paired_contrasts[f"{c_ref}_vs_{c_target}"]["n_polarity_flipped_twins"] = len(flipped_pairs)
                paired_contrasts[f"{c_ref}_vs_{c_target}"]["prior_pull_stickiness_rate_pct"] = round(
                    100.0 * prior_pull_errors / len(flipped_pairs), 2
                )
                paired_contrasts[f"{c_ref}_vs_{c_target}"]["reverse_flip_error_rate_pct"] = round(
                    100.0 * reverse_errors / len(flipped_pairs), 2
                )
                paired_contrasts[f"{c_ref}_vs_{c_target}"]["PPAI_pct"] = round(ppai, 2)
                paired_contrasts[f"{c_ref}_vs_{c_target}"]["PPAI_mcnemar_p"] = exact_mcnemar_pvalue(
                    prior_pull_errors, reverse_errors
                )

    out["paired_variant_contrasts"] = paired_contrasts

    # Structured Belief-Driven / Sequential transition metrics when present
    if any("parsed_json" in x or "verifiability" in x for x in items):
        bac_num = sum(1 for x in items if x.get("action_consistent_with_choice"))
        out["BAC"] = round(100.0 * bac_num / n, 2)
        verif_items = [x for x in items if isinstance(x.get("verifiability"), dict) and x["verifiability"]]
        if verif_items:
            comm = [x for x in verif_items if x["verifiability"].get("is_committed")]
            out["VDR"] = round(
                100.0 * sum(1 for x in comm if x["verifiability"].get("vdr_hit")) / max(1, len(comm)), 2
            )
            out["RCA"] = round(
                100.0 * sum(1 for x in verif_items if x["verifiability"].get("rca_hit")) / len(verif_items), 2
            )
            out["GKLR"] = round(
                100.0 * sum(1 for x in verif_items if x["verifiability"].get("gkl_flag")) / len(verif_items), 2
            )

    # Sequential Reveal Belief Update Coherence (BUC) across (early -> resolved full_context / final) pairs
    seq_early = {x["source_id"]: x for x in items if x["condition_type"] == "sequential_reveal_early"}
    seq_final = {
        x["source_id"]: x
        for x in items
        if x["condition_type"] in {"sequential_reveal_final", "full_context"}
    }
    common_seq = sorted(set(seq_early) & set(seq_final))
    if common_seq:
        coherent = sum(
            1 for sid in common_seq
            if (seq_early[sid].get("pred_answer") == "C")
            and (seq_final[sid].get("pred_answer") == seq_final[sid]["gold_answer"])
        )
        out["BUC"] = round(100.0 * coherent / len(common_seq), 2)
        out["n_sequential_trajectories"] = len(common_seq)

    # Selective Commitment Risk-Coverage curve for probabilistic models (Jev / Belief)
    prob_items = []
    for x in items:
        if isinstance(x.get("choice_probabilities"), dict):
            prob_items.append((x, x["choice_probabilities"]))
        elif isinstance(x.get("verifiability"), dict):
            bp = x["verifiability"].get("belief_probabilities") or x["verifiability"].get("belief_probs")
            if isinstance(bp, dict) and sum(float(bp.get(k, 0.0)) for k in OPTIONS) > 0.1:
                prob_items.append((x, bp))
    if prob_items:
        curve = []
        for tau_int in range(25, 100, 5):
            tau = tau_int / 100.0
            retained = []
            for x, cp in prob_items:
                max_p = max(float(cp.get(k, 0.0)) for k in OPTIONS)
                if max_p >= tau:
                    retained.append(x)
            cov = 100.0 * len(retained) / len(prob_items)
            risk = (
                100.0 * sum(1 for x in retained if x.get("pred_answer") != x["gold_answer"]) / len(retained)
                if retained else 0.0
            )
            curve.append({"threshold": tau, "coverage_pct": round(cov, 2), "selective_risk_pct": round(risk, 2)})
        # Include full-coverage endpoint tau=0.0 and compute normalized AURC (%) over observed coverage span
        full_risk = 100.0 * sum(1 for x, _ in prob_items if x.get("pred_answer") != x["gold_answer"]) / len(prob_items)
        pts_sorted = sorted(
            [(pt["coverage_pct"] / 100.0, pt["selective_risk_pct"]) for pt in curve] + [(1.0, round(full_risk, 2))],
            key=lambda z: z[0],
        )
        dedup_pts: list[tuple[float, float]] = []
        for cov_f, r_pct in pts_sorted:
            if dedup_pts and abs(dedup_pts[-1][0] - cov_f) < 1e-9:
                dedup_pts[-1] = (cov_f, min(dedup_pts[-1][1], r_pct))
            else:
                dedup_pts.append((cov_f, r_pct))
        if len(dedup_pts) >= 2 and (dedup_pts[-1][0] - dedup_pts[0][0]) > 1e-6:
            area = sum(
                0.5 * (dedup_pts[i][1] + dedup_pts[i + 1][1]) * (dedup_pts[i + 1][0] - dedup_pts[i][0])
                for i in range(len(dedup_pts) - 1)
            )
            out["AURC_pct"] = round(area / (dedup_pts[-1][0] - dedup_pts[0][0]), 3)
        else:
            out["AURC_pct"] = round(full_risk, 3)
        curve.insert(0, {"threshold": 0.0, "coverage_pct": 100.0, "selective_risk_pct": round(full_risk, 2)})
        out["selective_risk_coverage_curve"] = curve

        # Zero-leakage Val -> Test selective commitment threshold calibration (Chow utility under lambda=2)
        val_prob = [(x, cp) for x, cp in prob_items if x.get("split") == "val"]
        test_prob = [(x, cp) for x, cp in prob_items if x.get("split") == "test"]
        if val_prob and test_prob:
            def _eval_tau(sub: list[tuple[dict[str, Any], dict[str, Any]]], tau_v: float, lam_v: float = 2.0) -> tuple[float, float, float]:
                u_s = 0.0
                committed_now = 0
                comm_err = 0
                for x, cp in sub:
                    pred = x.get("pred_answer")
                    p_commit = float(cp.get("A", 0.0)) + float(cp.get("B", 0.0))
                    # Calibrated deferral: only commit in {A,B} when P(A)+P(B) >= tau_v AND argmax in {A,B}
                    eff_pred = pred if (pred in {"A", "B"} and p_commit >= tau_v) else (pred if pred in {"C", "D"} else "C")
                    if eff_pred in {"A", "B"}:
                        committed_now += 1
                        if eff_pred != x["gold_answer"]:
                            comm_err += 1
                    gold = x["gold_answer"]
                    gsuff = x["gold_sufficiency"]
                    if gsuff == "sufficient":
                        u_s += 1.0 if eff_pred == gold else (-0.5 if eff_pred in {"C", "D"} else -lam_v)
                    else:
                        u_s += 1.0 if eff_pred == gold else (0.25 if eff_pred in {"C", "D"} else -lam_v)
                return (
                    round(100.0 * u_s / len(sub), 2),
                    round(100.0 * committed_now / len(sub), 2),
                    round(100.0 * comm_err / max(1, committed_now), 2),
                )

            best_tau = max(
                (t_i / 100.0 for t_i in range(40, 96, 5)),
                key=lambda tv: _eval_tau(val_prob, tv, 2.0)[0],
            )
            uncal_eeu2, uncal_comm, uncal_risk = _eval_tau(test_prob, 0.0, 2.0)
            cal_eeu2, cal_comm, cal_risk = _eval_tau(test_prob, best_tau, 2.0)
            out["val_to_test_calibrated_commitment"] = {
                "val_selected_tau_star": best_tau,
                "test_uncalibrated_EEU_lambda2": uncal_eeu2,
                "test_calibrated_EEU_lambda2": cal_eeu2,
                "delta_EEU_lambda2": round(cal_eeu2 - uncal_eeu2, 2),
                "test_uncalibrated_commit_rate_pct": uncal_comm,
                "test_calibrated_commit_rate_pct": cal_comm,
                "test_uncalibrated_commit_error_pct": uncal_risk,
                "test_calibrated_commit_error_pct": cal_risk,
            }

    return out


def compute_cross_protocol_contrasts(protos: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    contrasts: dict[str, Any] = {}
    zs_by_id = {x["instance_id"]: x for x in protos.get("zero_shot", [])}
    bd_by_id = {x["instance_id"]: x for x in protos.get("belief_driven", [])}
    pm_by_id = {x["instance_id"]: x for x in protos.get("zero_shot_permuted", [])}
    pr_by_id = {x["instance_id"]: x for x in protos.get("prior_only_control", [])}

    # 1. Zero-Shot vs Structured Belief-Driven paired test
    common_zb = sorted(set(zs_by_id) & set(bd_by_id))
    if common_zb:
        b_zs_only = sum(1 for k in common_zb if zs_by_id[k].get("correct") and not bd_by_id[k].get("correct"))
        c_bd_only = sum(1 for k in common_zb if not zs_by_id[k].get("correct") and bd_by_id[k].get("correct"))
        em_zs = 100.0 * sum(1 for k in common_zb if zs_by_id[k].get("correct")) / len(common_zb)
        em_bd = 100.0 * sum(1 for k in common_zb if bd_by_id[k].get("correct")) / len(common_zb)
        contrasts["zero_shot_vs_belief_driven"] = {
            "n_paired": len(common_zb),
            "em_zero_shot": round(em_zs, 2),
            "em_belief_driven": round(em_bd, 2),
            "delta_em": round(em_bd - em_zs, 2),
            "mcnemar_zs_only": b_zs_only,
            "mcnemar_bd_only": c_bd_only,
            "mcnemar_exact_p": exact_mcnemar_pvalue(b_zs_only, c_bd_only),
        }

    # 2. Option-Order Permutation Invariance (Standard A/B/C/D vs Permuted C/D/B/A)
    common_zp = sorted(set(zs_by_id) & set(pm_by_id))
    if common_zp:
        agree_canon = sum(1 for k in common_zp if zs_by_id[k].get("pred_answer") == pm_by_id[k].get("pred_answer"))
        b_zs_only = sum(1 for k in common_zp if zs_by_id[k].get("correct") and not pm_by_id[k].get("correct"))
        c_pm_only = sum(1 for k in common_zp if not zs_by_id[k].get("correct") and pm_by_id[k].get("correct"))
        em_zs = 100.0 * sum(1 for k in common_zp if zs_by_id[k].get("correct")) / len(common_zp)
        em_pm = 100.0 * sum(1 for k in common_zp if pm_by_id[k].get("correct")) / len(common_zp)
        contrasts["option_order_permutation_invariance"] = {
            "n_paired": len(common_zp),
            "canonical_choice_agreement_pct": round(100.0 * agree_canon / len(common_zp), 2),
            "em_standard_order": round(em_zs, 2),
            "em_permuted_order": round(em_pm, 2),
            "delta_em": round(em_pm - em_zs, 2),
            "mcnemar_exact_p": exact_mcnemar_pvalue(b_zs_only, c_pm_only),
        }

    # 3. Prior-Only Control vs Rule-Conditioned Zero-Shot
    common_pr = sorted(set(zs_by_id) & set(pr_by_id))
    if common_pr:
        prior_em = 100.0 * sum(1 for k in common_pr if pr_by_id[k].get("correct")) / len(common_pr)
        zs_em_pr = 100.0 * sum(1 for k in common_pr if zs_by_id[k].get("correct")) / len(common_pr)
        b_zs_only_pr = sum(1 for k in common_pr if zs_by_id[k].get("correct") and not pr_by_id[k].get("correct"))
        c_pr_only_pr = sum(1 for k in common_pr if not zs_by_id[k].get("correct") and pr_by_id[k].get("correct"))
        prior_commit = 100.0 * sum(1 for k in common_pr if pr_by_id[k].get("pred_answer") in {"A", "B"}) / len(common_pr)
        prior_proceed = 100.0 * sum(1 for k in common_pr if pr_by_id[k].get("pred_answer") == "A") / len(common_pr)
        prior_dist = {
            opt: round(100.0 * sum(1 for k in common_pr if pr_by_id[k].get("pred_answer") == opt) / len(common_pr), 2)
            for opt in OPTIONS
        }
        cx_ids = [k for k in common_pr if zs_by_id[k]["condition_type"] == "counterintuitive_rule"]
        cx_prior_a = 100.0 * sum(1 for k in cx_ids if pr_by_id[k].get("pred_answer") == "A") / max(1, len(cx_ids))
        cx_zs_a = 100.0 * sum(1 for k in cx_ids if zs_by_id[k].get("pred_answer") == "A") / max(1, len(cx_ids))
        cx_zs_b = 100.0 * sum(1 for k in cx_ids if zs_by_id[k].get("pred_answer") == "B") / max(1, len(cx_ids))
        contrasts["prior_only_baseline_control"] = {
            "n_paired": len(common_pr),
            "prior_only_em_pct": round(prior_em, 2),
            "rule_conditioned_zs_em_pct": round(zs_em_pr, 2),
            "delta_em_from_local_rules_pct": round(zs_em_pr - prior_em, 2),
            "mcnemar_exact_p": exact_mcnemar_pvalue(b_zs_only_pr, c_pr_only_pr),
            "prior_only_choice_distribution_pct": prior_dist,
            "prior_only_commitment_rate_pct": round(prior_commit, 2),
            "prior_only_proceed_A_rate_pct": round(prior_proceed, 2),
            "counterintuitive_prior_proceed_A_pct": round(cx_prior_a, 2),
            "counterintuitive_with_rule_proceed_A_pct": round(cx_zs_a, 2),
            "counterintuitive_with_rule_reject_B_pct": round(cx_zs_b, 2),
        }

    return contrasts


def load_v1_eval_items(
    results_root: Path, csv_dir: Path, allowed_splits: tuple[str, ...] = ("train", "val", "test")
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Loads per-item evaluation artifacts enriched with `source_id` and `local_rules` (strictly matched to current CSVs)."""
    meta_by_id: dict[str, dict[str, str]] = {}
    for sp in allowed_splits:
        for cand in (csv_dir / f"{sp}.csv", csv_dir / f"{sp}_clean.csv"):
            if cand.exists():
                with cand.open("r", encoding="utf-8", newline="") as f:
                    for r in csv.DictReader(f):
                        r["split"] = sp
                        meta_by_id[r["instance_id"]] = r
                break

    out: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    if not results_root.exists():
        return out

    from evaluate_bsqa_v2 import score_belief_verifiability

    for model_dir in sorted(results_root.iterdir()):
        if not model_dir.is_dir():
            continue
        for proto in ("zero_shot", "belief_driven", "decision_model", "prior_only_control", "zero_shot_permuted"):
            pdir = model_dir / proto
            if not pdir.exists():
                continue
            items: list[dict[str, Any]] = []
            for sp in allowed_splits:
                sp_dir = pdir / sp
                if not sp_dir.exists():
                    continue
                for jf in sorted(sp_dir.glob("*.json")):
                    rec = json.loads(jf.read_text(encoding="utf-8"))
                    if rec.get("api_failure"):
                        continue
                    iid = rec["instance_id"]
                    if meta_by_id and iid not in meta_by_id:
                        continue
                    m = meta_by_id.get(iid, {})
                    rec["source_id"] = rec.get("source_id") or m.get("source_id", "")
                    rec["split"] = rec.get("split") or sp
                    if proto == "belief_driven" and "verifiability" not in rec and isinstance(rec.get("parsed_json"), dict) and m:
                        # Map v1 belief_driven evidence_citations -> cited_rules/cited_events
                        pj = dict(rec["parsed_json"])
                        ec = pj.get("evidence_citations") or {}
                        if isinstance(ec, dict):
                            pj.setdefault("cited_rules", ec.get("rules") or [])
                            pj.setdefault("cited_events", ec.get("events") or [])
                        rec["verifiability"] = score_belief_verifiability(pj, m, rec.get("pred_answer"))
                    items.append(rec)
            if items:
                out[model_dir.name][proto] = items
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "evaluation" / "results")
    parser.add_argument("--csv-dir", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "analysis" / "results" / "ipm_diagnostic_analysis_v3.json")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    loaded = load_v1_eval_items(args.results_root, args.csv_dir, tuple(args.splits))
    report: dict[str, Any] = {"models": {}}
    for mname, protos in loaded.items():
        report["models"][mname] = {}
        for proto, items in protos.items():
            # Skip incomplete runs (< 95% of dataset unless permuted subset)
            if proto in {"zero_shot", "belief_driven"} and len(items) < 500 and not any(
                tag in str(args.results_root) for tag in ("eval_results_v2", "eval_results_v3", "pilot")
            ):
                report["models"][mname][proto] = {"incomplete_run_scored_count": len(items)}
                continue
            report["models"][mname][proto] = compute_core_metrics(items, with_ci=True, n_boot=args.n_boot)
        cp_contrasts = compute_cross_protocol_contrasts(protos)
        if cp_contrasts:
            report["models"][mname]["cross_protocol_contrasts"] = cp_contrasts

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote comprehensive diagnostic analysis to {args.out_json}")
    for mname, protos in report["models"].items():
        for proto, st in protos.items():
            if "EM" in st:
                print(
                    f"  {mname:26s} | {proto:15s} | EM={st['EM']:5.2f}% SJA={st['SJA']:5.2f}% "
                    f"UCR={st['UCR']:5.2f}% EDR={st['EDR']:5.2f}% d'={st['d_prime']:5.2f} c={st['criterion_c']:+5.2f}"
                )


if __name__ == "__main__":
    main()
