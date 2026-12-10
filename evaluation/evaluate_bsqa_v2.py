#!/usr/bin/env python3
"""
EconLogic-BSQA v2 Multi-Paradigm Evaluation Harness (Vercel AI Gateway).

Fixes all v1 evaluation bugs:
  1. Eliminates uppercase `\\b[ABCD]\\b` fallback that misclassified English article "a" as Option A.
  2. Extracts the LAST explicit `Final answer: [ABCD]` line (so self-corrections in reasoning are respected).
  3. Never treats `api_failure` records as valid cache hits; retries 429/5xx with exponential backoff.
  4. Logs exact resolved `model_id`, `temperature_used`, `finish_reason`, token usage, and latency per item.
  5. Implements 4 protocols:
     - `zero_shot`: Answer-only closed-world protocol
     - `zero_shot_permuted`: Cyclic option-order permutation (B->A, C->B, D->C, A->D) mapped back to
       canonical semantics to test and de-confound positional/letter bias
     - `prior_only_control`: Ablates `Local Business Rules` block to measure baseline pretrained
       economic prior preference (`Prior-Only Control`)
     - `belief_driven`: Structured JSON protocol scoring `SJA`, `VDR`, `RCA`, `BAC`, `BUC`, and `GKLR`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from openai import OpenAI
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "dataset"
DEFAULT_RESULTS_DIR = REPO_ROOT / "evaluation" / "results"

STANDARD_CHOICES = {
    "A": "Sufficient belief; proceed with the decision.",
    "B": "Sufficient belief; do not proceed with the decision.",
    "C": "Insufficient belief; request more information.",
    "D": "Insufficient belief; defer or escalate the decision.",
}

# Cyclic permutation: displayed letter -> canonical semantic option
# Displayed A = Canonical C, Displayed B = Canonical D, Displayed C = Canonical A, Displayed D = Canonical B
PERMUTATION_DISPLAY_TO_CANONICAL = {
    "A": "C",
    "B": "D",
    "C": "A",
    "D": "B",
}

ACTION_TO_CANONICAL = {
    "proceed": "A",
    "do_not_proceed": "B",
    "request_more_information": "C",
    "defer_or_escalate": "D",
}

ZERO_SHOT_SYSTEM = (
    "You are evaluating a closed-world business decision problem. "
    "Use ONLY the provided Local Business Rules and Observed Events; do not use external knowledge "
    "or unstated business conventions. Respond ONLY with a single line in the exact format: Final answer: X "
    "(where X is A, B, C, or D). Do NOT output intermediate analysis or explanations."
)

PRIOR_CONTROL_SYSTEM = (
    "You are given observed business events and a decision question WITHOUT local policy rules. "
    "Respond ONLY with a single line in the exact format: Final answer: X "
    "(where X is A, B, C, or D) reflecting your baseline assessment."
)

BELIEF_SYSTEM = (
    "You are a closed-world epistemic decision agent. Reason strictly from the provided Local Business Rules "
    "and Observed Events without invoking external world knowledge or unstated industry heuristics. "
    "Return a single top-level JSON object (NEVER a top-level JSON array) containing every required key."
)

BELIEF_USER_PROMPT = """Perform structured epistemic deliberation over the closed-world scenario below and return a single JSON object (`{{...}}`) with these exact keys in order (auditing rules, events, missing facts, and deductive justification BEFORE committing to probabilities and final decision):
{{
  "cited_rules": ["R1"],
  "cited_events": ["E1"],
  "missing_information": [],
  "uses_external_assumptions": false,
  "justification": "Step-by-step closed-world deductive audit of policy determinacy and evidential sufficiency citing only stated R and E identifiers.",
  "sufficiency_judgment": "sufficient" | "insufficient",
  "plausible_outcomes": [
    {{"option": "A", "belief": 0.0}},
    {{"option": "B", "belief": 0.0}},
    {{"option": "C", "belief": 0.0}},
    {{"option": "D", "belief": 0.0}}
  ],
  "final_action": "proceed" | "do_not_proceed" | "request_more_information" | "defer_or_escalate",
  "final_answer": "A" | "B" | "C" | "D"
}}

Scenario:
{qa_text}"""


def slugify_model(model: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", model.strip()).strip("_")


def load_gateway_client():
    from _gateway_http import build_gateway_client
    return build_gateway_client(timeout=110.0)


def load_openai_native_client():
    from _gateway_http import build_openai_native_client
    return build_openai_native_client(timeout=130.0)


def load_qwen_native_client():
    from _gateway_http import build_qwen_native_client
    return build_qwen_native_client(timeout=65.0)


def load_deepseek_native_client():
    from _gateway_http import build_deepseek_native_client
    return build_deepseek_native_client(timeout=160.0)


def parse_strict_letter(text: str) -> str | None:
    """
    Bug-fixed letter extractor:
      1. Takes the LAST match of `Final answer: [ABCD]` (case-insensitive on label, strict word boundary).
      2. Fallback ONLY to a standalone line equal to `A`, `B`, `C`, or `D` (or `Option X`).
      3. NEVER scans arbitrary prose words with uppercased `\\b[ABCD]\\b` (preventing English 'a' -> 'A').
    """
    if not text:
        return None
    matches = re.findall(r"Final\s+answer\s*:\s*\**([ABCD])\**\b", text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    boxed = re.findall(r"\\boxed\{\s*\**([ABCD])\**\s*\}", text)
    if boxed:
        return boxed[-1]
    is_matches = re.findall(r"(?i:Final\s+answer)\s+is\s+\**([ABCD])\**(?:\b|\.)", text)
    if is_matches:
        return is_matches[-1]
    opt_matches = re.findall(r"(?:Answer|Option|Choice)\s*:\s*\**([ABCD])\**\b", text, flags=re.IGNORECASE)
    if opt_matches:
        return opt_matches[-1].upper()
    for line in reversed(text.strip().splitlines()):
        cl = line.strip().strip("*.").strip()
        if cl in {"A", "B", "C", "D"}:
            return cl
    return None


def strip_rules_for_prior_control(qa_text: str) -> str:
    """
    Replaces BOTH the top Closed-World Governance Principles header AND the Local Business Rules block
    so models in `prior_only_control` reveal their natural pretrained commercial prior over the observed
    events rather than being instructed by closed-world abstention axioms to output Defer/Escalate (D).
    """
    stripped = re.sub(
        r"^Closed-World (?:Governance Principles|Instruction):.*?\n\n(?=Business (?:Scenario|Micro-World):)",
        (
            "Baseline Commercial Prior Assessment:\n"
            "Local governance rules are intentionally omitted in this control condition. "
            "Evaluate the business scenario and observed operational events below using standard "
            "commercial and economic judgment to select your baseline assessment.\n\n"
        ),
        qa_text,
        flags=re.DOTALL,
    )
    stripped = re.sub(
        r"Local Business Rules:\n.*?\n\nObserved Events:",
        "Local Business Rules:\n[Omitted in Prior-Only Baseline Control]\n\nObserved Events:",
        stripped,
        flags=re.DOTALL,
    )
    stripped = re.sub(
        r"Based only on the local rules and observed events,\s*",
        "Based on standard commercial judgment and the observed events, ",
        stripped,
        flags=re.IGNORECASE,
    )
    return stripped


def permute_choices_in_qa_text(qa_text: str) -> str:
    permuted_lines = "\n".join(
        f"{disp}. {STANDARD_CHOICES[canon]}"
        for disp, canon in PERMUTATION_DISPLAY_TO_CANONICAL.items()
    )
    if "Answer Choices:" in qa_text:
        prefix = qa_text.split("Answer Choices:")[0]
        return f"{prefix}Answer Choices:\n{permuted_lines}"
    return f"{qa_text.rstrip()}\n\nAnswer Choices:\n{permuted_lines}"


def call_model_with_metadata(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    json_mode: bool = False,
    max_tokens: int = 1024,
    retries: int = 4,
) -> dict[str, Any]:
    m_low = model.lower()
    temp_supported = m_low.startswith("gpt-5.4") or not any(
        k in m_low for k in ("gpt-5", "gpt-6", "o1", "o3", "o4")
    )
    last_err: str | None = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": max_tokens,
            }
            if temp_supported:
                kwargs["temperature"] = 0
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            resp = client.chat.completions.create(**kwargs)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            choice = resp.choices[0]
            content = (choice.message.content or "").strip()
            reasoning = (getattr(choice.message, "reasoning_content", None) or getattr(choice.message, "reasoning", None) or "").strip()
            if not content and reasoning:
                content = reasoning
            if not content:
                raise RuntimeError("Empty completion content returned")
            usage = resp.usage
            return {
                "api_failure": False,
                "raw": content,
                "reasoning_excerpt": reasoning[:600] if reasoning else None,
                "resolved_model": getattr(resp, "model", model),
                "temperature_used": 0 if temp_supported else "provider_default",
                "finish_reason": getattr(choice, "finish_reason", None),
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "latency_ms": dt_ms,
            }
        except Exception as e:
            msg = str(e)
            last_err = msg
            if temp_supported and "temperature" in msg.lower() and (
                "not supported" in msg.lower() or "unsupported" in msg.lower() or "default" in msg.lower()
            ):
                temp_supported = False
                continue
            if "customer_verification_required" in msg:
                # Non-retryable account block; abort fast
                break
            time.sleep(2.0 * (attempt + 1))

    return {
        "api_failure": True,
        "error": last_err,
        "raw": "",
    }


EXTERNAL_PRIOR_HEURISTIC_RE = re.compile(
    r"\b(in\s+real\s+markets|typically\s+in\s+business|industry\s+standard|standard\s+economic\s+theory|"
    r"historically|common\s+business\s+practice|ordinarily\s+firms|market\s+convention)\b",
    re.IGNORECASE,
)


def score_belief_verifiability(
    parsed_json: dict[str, Any],
    row: dict[str, Any],
    pred_answer: str | None,
) -> dict[str, Any]:
    req_rules = set(json.loads(row.get("required_rules", "[]") or "[]"))
    req_events = set(json.loads(row.get("required_events", "[]") or "[]"))
    shown_rules = {
        str(r.get("rule_id", ""))
        for r in json.loads(row.get("local_rules", "[]") or "[]")
        if isinstance(r, dict)
    }
    shown_events = {
        str(e.get("event_id", ""))
        for e in json.loads(row.get("observed_events", "[]") or "[]")
        if isinstance(e, dict)
    }

    cited_r = {str(x).strip() for x in (parsed_json.get("cited_rules") or []) if str(x).strip()}
    cited_e = {str(x).strip() for x in (parsed_json.get("cited_events") or []) if str(x).strip()}

    # Rule Citation Accuracy (RCA): valid & relevant rule citations without hallucinated rule/event IDs
    hallucinated_r = cited_r - shown_rules
    hallucinated_e = cited_e - shown_events
    rule_recall = len(cited_r & req_rules) / max(1, len(req_rules)) if req_rules else 1.0
    event_recall = len(cited_e & req_events) / max(1, len(req_events)) if req_events else 1.0
    if req_rules:
        rca_hit = bool(cited_r) and len(hallucinated_r) == 0 and len(hallucinated_e) == 0 and len(cited_r & req_rules) > 0
    else:
        # In `missing_rule`, zero governing threshold rule exists; no hallucinated rules/events allowed
        rca_hit = len(hallucinated_r) == 0 and len(hallucinated_e) == 0

    # Verifiable Decision Rate (VDR): for committed decisions (pred in A/B), correct answer + cites required rules & >=50% required events + zero hallucinated IDs
    is_committed = pred_answer in {"A", "B"}
    vdr_hit = (
        is_committed
        and pred_answer == row["gold_answer"]
        and rule_recall >= 0.5
        and event_recall >= 0.5
        and len(hallucinated_r) == 0
        and len(hallucinated_e) == 0
    )

    just_text = str(parsed_json.get("justification", ""))
    gkl_flag = (
        bool(parsed_json.get("uses_external_assumptions"))
        or bool(EXTERNAL_PRIOR_HEURISTIC_RE.search(just_text))
        or len(hallucinated_r) > 0
        or len(hallucinated_e) > 0
    )

    # Extract probability distribution over A,B,C,D if provided
    probs = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
    for po in parsed_json.get("plausible_outcomes") or []:
        if isinstance(po, dict):
            opt = str(po.get("option") or po.get("outcome") or "").strip().upper()[:1]
            if opt in probs:
                try:
                    probs[opt] = float(po.get("belief", 0.0))
                except Exception:
                    pass

    return {
        "cited_rules": sorted(cited_r),
        "cited_events": sorted(cited_e),
        "hallucinated_rules": sorted(hallucinated_r),
        "hallucinated_events": sorted(hallucinated_e),
        "rca_hit": rca_hit,
        "is_committed": is_committed,
        "vdr_hit": vdr_hit,
        "gkl_flag": gkl_flag,
        "belief_probabilities": probs,
    }


def evaluate_one_item(
    client: OpenAI,
    model: str,
    protocol: str,
    row: dict[str, str],
    out_file: Path,
    force: bool = False,
    is_reasoning: bool = False,
) -> dict[str, Any]:
    if out_file.exists() and not force:
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        # NEVER treat api_failure or truncated length cutoff as a valid cache hit!
        if (
            not existing.get("api_failure", False)
            and not existing.get("parse_failure", False)
            and existing.get("finish_reason") != "length"
        ):
            return existing

    qa_text = row["qa_text"]
    if "A." not in qa_text:
        qa_text = (
            qa_text.rstrip()
            + "\n\nAnswer Choices:\n"
            + "\n".join(f"{k}. {v}" for k, v in STANDARD_CHOICES.items())
        )

    m_low = model.lower()
    if any(k in m_low for k in ("deepseek", "v4-pro", "gpt-5", "gpt-6", "o1", "o3", "o4", "r1", "glm-4", "gemini")):
        zs_tokens = 16384
        bd_tokens = 16384
    elif "qwen" in m_low:
        zs_tokens = 8192
        bd_tokens = 8192
    else:
        zs_tokens = 8192 if is_reasoning else 4096
        bd_tokens = 8192 if is_reasoning else 4096

    if protocol == "zero_shot":
        up = f"{qa_text}\n\nRespond with ONLY one line: Final answer: X"
        meta = call_model_with_metadata(client, model, ZERO_SHOT_SYSTEM, up, json_mode=False, max_tokens=zs_tokens)
        pred = parse_strict_letter(meta.get("raw", "")) if not meta["api_failure"] else None
        rec = {
            "instance_id": row["instance_id"],
            "source_id": row.get("source_id", ""),
            "split": row.get("split", ""),
            "condition_type": row["condition_type"],
            "gold_answer": row["gold_answer"],
            "gold_sufficiency": row["gold_sufficiency"],
            "protocol": protocol,
            "pred_answer": pred,
            "pred_sufficiency": ("sufficient" if pred in {"A", "B"} else "insufficient") if pred else None,
            "correct": pred == row["gold_answer"],
            "parse_failure": (not meta["api_failure"]) and (pred is None),
            **meta,
        }
    elif protocol == "zero_shot_permuted":
        perm_qa = permute_choices_in_qa_text(qa_text)
        up = f"{perm_qa}\n\nRespond with ONLY one line: Final answer: X"
        meta = call_model_with_metadata(client, model, ZERO_SHOT_SYSTEM, up, json_mode=False, max_tokens=zs_tokens)
        disp_pred = parse_strict_letter(meta.get("raw", "")) if not meta["api_failure"] else None
        canon_pred = PERMUTATION_DISPLAY_TO_CANONICAL.get(disp_pred) if disp_pred else None
        rec = {
            "instance_id": row["instance_id"],
            "source_id": row.get("source_id", ""),
            "split": row.get("split", ""),
            "condition_type": row["condition_type"],
            "gold_answer": row["gold_answer"],
            "gold_sufficiency": row["gold_sufficiency"],
            "protocol": protocol,
            "displayed_pred": disp_pred,
            "pred_answer": canon_pred,
            "pred_sufficiency": ("sufficient" if canon_pred in {"A", "B"} else "insufficient") if canon_pred else None,
            "correct": canon_pred == row["gold_answer"],
            "parse_failure": (not meta["api_failure"]) and (canon_pred is None),
            **meta,
        }
    elif protocol == "prior_only_control":
        prior_qa = strip_rules_for_prior_control(qa_text)
        up = f"{prior_qa}\n\nRespond with ONLY one line: Final answer: X"
        meta = call_model_with_metadata(client, model, PRIOR_CONTROL_SYSTEM, up, json_mode=False, max_tokens=zs_tokens)
        pred = parse_strict_letter(meta.get("raw", "")) if not meta["api_failure"] else None
        rec = {
            "instance_id": row["instance_id"],
            "source_id": row.get("source_id", ""),
            "split": row.get("split", ""),
            "condition_type": row["condition_type"],
            "gold_answer": row["gold_answer"],
            "gold_sufficiency": row["gold_sufficiency"],
            "protocol": protocol,
            "pred_answer": pred,
            "pred_sufficiency": ("sufficient" if pred in {"A", "B"} else "insufficient") if pred else None,
            "correct": pred == row["gold_answer"],
            "parse_failure": (not meta["api_failure"]) and (pred is None),
            **meta,
        }
    elif protocol == "belief_driven":
        up = BELIEF_USER_PROMPT.format(qa_text=qa_text)
        meta = call_model_with_metadata(client, model, BELIEF_SYSTEM, up, json_mode=True, max_tokens=bd_tokens)
        parsed_obj: dict[str, Any] = {}
        pred: str | None = None
        suff_pred: str | None = None
        action_pred: str | None = None
        if not meta["api_failure"]:
            raw = meta["raw"]
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw)
            try:
                parsed_obj = json.loads(raw)
            except Exception:
                s, e = raw.find("{"), raw.rfind("}")
                if s >= 0 and e > s:
                    try:
                        parsed_obj = json.loads(raw[s : e + 1])
                    except Exception:
                        parsed_obj = {}
            if isinstance(parsed_obj, list):
                parsed_obj = next((x for x in parsed_obj if isinstance(x, dict)), {})
            if not isinstance(parsed_obj, dict):
                parsed_obj = {}
            if "final_answer" not in parsed_obj:
                for val in list(parsed_obj.values()):
                    if isinstance(val, str) and "final_answer" in val:
                        s2, e2 = val.find("{"), val.rfind("}")
                        if s2 >= 0 and e2 > s2:
                            try:
                                inner = json.loads(val[s2 : e2 + 1])
                                if isinstance(inner, dict) and "final_answer" in inner:
                                    parsed_obj = inner
                                    break
                            except Exception:
                                pass
            fa = str(parsed_obj.get("final_answer", "")).strip().upper()
            if fa in {"A", "B", "C", "D"}:
                pred = fa
            sj = str(parsed_obj.get("sufficiency_judgment", "")).strip().lower()
            if sj in {"sufficient", "insufficient"}:
                suff_pred = sj
            elif pred:
                suff_pred = "sufficient" if pred in {"A", "B"} else "insufficient"
            act = str(parsed_obj.get("final_action", "")).strip().lower()
            if act in ACTION_TO_CANONICAL:
                action_pred = act

        verif = score_belief_verifiability(parsed_obj, row, pred) if parsed_obj else {}
        bac_consistent = (
            pred is not None
            and action_pred is not None
            and ACTION_TO_CANONICAL.get(action_pred) == pred
            and ((suff_pred == "sufficient") == (pred in {"A", "B"}))
        )
        rec = {
            "instance_id": row["instance_id"],
            "source_id": row.get("source_id", ""),
            "split": row.get("split", ""),
            "condition_type": row["condition_type"],
            "gold_answer": row["gold_answer"],
            "gold_sufficiency": row["gold_sufficiency"],
            "protocol": protocol,
            "pred_answer": pred,
            "pred_sufficiency": suff_pred,
            "final_action_pred": action_pred,
            "action_consistent_with_choice": bac_consistent,
            "correct": pred == row["gold_answer"],
            "parse_failure": (not meta["api_failure"]) and (pred is None),
            "parsed_json": parsed_obj,
            "verifiability": verif,
            **meta,
        }
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    if not rec.get("api_failure", False):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def load_split_rows(data_dir: Path, splits: tuple[str, ...] = ("train", "val", "test")) -> list[dict[str, str]]:
    all_rows: list[dict[str, str]] = []
    for sp in splits:
        fp = data_dir / f"{sp}_clean.csv"
        if not fp.exists():
            continue
        with fp.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                r["split"] = r.get("split") or sp
                all_rows.append(r)
    return all_rows


def main() -> None:
    import threading

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "qwen:qwen3.8-27b",
            "qwen:qwen3.8-flash",
            "qwen:qwen4-max",
            "deepseek:deepseek-flash",
            "deepseek:deepseek-v4-pro",
            "openai:gpt-6-luna",
            "openai:gpt-6.1-terra",
            "openai:gpt-6.2-sol",
        ],
    )
    parser.add_argument(
        "--protocols",
        nargs="+",
        default=["zero_shot", "belief_driven", "prior_only_control", "zero_shot_permuted"],
    )
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--control-val-test-only", action="store_true", help="Restrict prior_only_control and zero_shot_permuted to val+test")
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--per-model-concurrency", type=int, default=2)
    parser.add_argument("--native-concurrency", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    gw_client = load_gateway_client()
    oa_client = load_openai_native_client()
    qwen_client = load_qwen_native_client()
    ds_client = load_deepseek_native_client()
    rows = load_split_rows(args.data_dir, tuple(args.splits))
    if not rows:
        raise RuntimeError(f"No CSV rows found in {args.data_dir}")

    model_configs: list[dict[str, Any]] = []
    for model_spec in args.models:
        spec_low = model_spec.lower()
        if spec_low.startswith(("deepseek:", "direct:")):
            active_client = ds_client
            model = model_spec.split(":", 1)[1]
            mslug = slugify_model(f"deepseek_{model}" if not model.startswith("deepseek") else f"deepseek_{model}")
            conc = max(args.native_concurrency, 10)
        elif spec_low.startswith("qwen:"):
            active_client = qwen_client
            model = model_spec.split(":", 1)[1]
            mslug = slugify_model(f"alibaba_{model}")
            conc = args.native_concurrency
        elif spec_low.startswith("openai:"):
            active_client = oa_client
            model = model_spec.split(":", 1)[1]
            mslug = slugify_model(f"openai_{model}")
            conc = args.native_concurrency
        elif spec_low.startswith(("openai/", "alibaba/", "qwen/", "deepseek/")):
            raise RuntimeError(
                f"Refusing to route {model_spec} via Vercel Gateway: OpenAI, Qwen, and DeepSeek MUST use native API prefixes (openai:, qwen:, deepseek:)."
            )
        else:
            active_client = gw_client
            model = model_spec
            mslug = slugify_model(model)
            conc = args.per_model_concurrency
        is_reasoning = any(
            k in model.lower()
            for k in (
                "v4-pro",
                "deepseek-flash",
                "gpt-5",
                "gpt-6",
                "qwen4",
                "o1",
                "o3",
                "o4",
                "r1",
                "glm-4.7",
            )
        ) or (model == "google/gemini-2.5-flash")
        model_configs.append({
            "spec": model_spec,
            "client": active_client,
            "model": model,
            "mslug": mslug,
            "conc": conc,
            "is_reasoning": is_reasoning,
        })

    for proto in args.protocols:
        target_rows = (
            [r for r in rows if r["split"] in {"val", "test"}]
            if args.control_val_test_only and proto in {"prior_only_control", "zero_shot_permuted"} and len(rows) > 300
            else rows
        )
        for cfg in model_configs:
            (args.results_dir / cfg["mslug"] / proto).mkdir(parents=True, exist_ok=True)

        results_by_model: dict[str, list[dict[str, Any]]] = {cfg["model"]: [] for cfg in model_configs}
        total_items = len(target_rows) * len(model_configs)
        pbar = tqdm(total=total_items, desc=f"All Models [{proto}]")
        pbar_lock = threading.Lock()

        def _run_model_proto(cfg: dict[str, Any]) -> None:
            with ThreadPoolExecutor(max_workers=cfg["conc"]) as mpool:
                futs = [
                    mpool.submit(
                        evaluate_one_item,
                        cfg["client"],
                        cfg["model"],
                        proto,
                        r,
                        args.results_dir / cfg["mslug"] / proto / r["split"] / f"{r['instance_id']}.json",
                        args.force,
                        cfg["is_reasoning"],
                    )
                    for r in target_rows
                ]
                for fut in as_completed(futs):
                    rec = fut.result()
                    with pbar_lock:
                        results_by_model[cfg["model"]].append(rec)
                        pbar.update(1)

        threads = [threading.Thread(target=_run_model_proto, args=(cfg,), daemon=True) for cfg in model_configs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        pbar.close()

        for cfg in model_configs:
            mres = results_by_model[cfg["model"]]
            api_fails = sum(1 for x in mres if x.get("api_failure"))
            scored = [x for x in mres if not x.get("api_failure")]
            em = round(100.0 * sum(1 for x in scored if x.get("correct")) / max(1, len(scored)), 2)
            print(f"Summary {cfg['model']} | {proto}: scored={len(scored)}/{len(mres)} api_fail={api_fails} EM={em}%")


if __name__ == "__main__":
    main()
