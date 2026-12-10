#!/usr/bin/env python3
"""
EconLogic-BSQA v3 Anti-Shortcut Frontier Curation Pipeline (from Original EconLogicQA).

Key Methodological & Anti-Shortcut Guarantees:
  1. 100% Frontier & Strictly Non-Circular Model Separation (Native Provider APIs):
     - Stage 1a (Strict Enterprise/Commercial Domain Pre-Screen): `openai:gpt-6.2-astra`
     - Stage 1b (De-Contextualized Closed-World Spec Synthesis + 1-Pass Ambiguity Repair): `openai:gpt-6.2-astra`
     - Stage 2 (Deterministic 1-to-8 Constant-Cardinality Compiler & Symbolic Entailment Solver): Pure Python
     - Stage 3 (Cross-Family Blind Entailment Gate, Strict 8/8 Unanimous Match):
       `qwen:kimi/kimi-k3.1-pro` (Moonshot AI) x `qwen:glm-5.3` (Zhipu AI)
     Zero overlap with all 15 evaluated systems (12 autoregressive LLMs across OpenAI, DeepSeek,
     Alibaba Qwen, Zhipu GLM, and Google Gemini, plus 3 native probabilistic decision models:
     Parallel Decisions, TypeSafe Jev-1.14, and Microsoft Decision-1.1).
  2. Constant-Cardinality Symmetric 1-to-8 Expansion (`4 Rules x 4 Events` on 100% of Instances):
     - Eliminates rule-count and event-count shortcuts (`len(local_rules) == 4` and `len(observed_events) == 4`
       across all 8 variants: `full_context`, `disqualifying_evidence`, `counterintuitive_rule`,
       `missing_evidence`, `ambiguous_evidence`, `sequential_reveal_early`, `missing_rule`, `policy_conflict`).
     - Deterministically shuffles displayed rule order (`R1..R4`) and event order (`E1..E4`) per instance.
     - Zero byte-for-byte duplicate prompts across variants.
  3. Zero Lexical, Positional, or Option-Letter Shortcuts:
     - Zero hardcoded option letters `(A)/(B)/(C)/(D)` in prose (`zero_shot_permuted` 100% consistent).
     - `ambiguous_evidence` places conflicting subsystem records into two separate plain declarative event lines
       (banning single-sentence `while / whereas / however / contradict` cues).
     - `counterintuitive_rule` bans template cliches (`containment charter`, `saturation`, `override trigger`).
     - Dynamic Source Proper-Noun & Prefix-Stem Gate blocks partial truncations (e.g., `Cadarache -> Cadar`).
     - Built-in Adversarial Surface-Heuristic Audit verifies near-chance surface predictability in report JSON.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ECONLOGIC_DIR = REPO_ROOT / "econ_logic_qa"
V2_DATA_DIR = REPO_ROOT / "dataset"

STANDARD_CHOICES = {
    "A": "Sufficient belief; proceed with the decision.",
    "B": "Sufficient belief; do not proceed with the decision.",
    "C": "Insufficient belief; request more information.",
    "D": "Insufficient belief; defer or escalate the decision.",
}

ALL_VARIANTS_ORDER = (
    "full_context",
    "disqualifying_evidence",
    "counterintuitive_rule",
    "missing_evidence",
    "ambiguous_evidence",
    "sequential_reveal_early",
    "missing_rule",
    "policy_conflict",
)

# Static forbidden real-world entities, geographies, technologies, and geopolitical cues
FORBIDDEN_LEAKAGE_RE = re.compile(
    r"\b(blockchain|cryptocurrency|bitcoin|ethereum|tokenized|tokenization|maecenas|coca-cola|pepsi|opec|"
    r"federal\s+reserve|covid-19|coronavirus|pandemic|wall\s+street|silicon\s+valley|amazon|apple|google|"
    r"tesla|microsoft|evergrande|iter\b|cadarache|russia|russian|ukraine|ukrainian|biden|putin|kremlin|"
    r"oligarch\w*|yacht\w*|pentagon|nato\b|china|chinese|united\s+states|american|france|french|european\s+union|"
    r"singapore|sec\b|fda\b|doj\b|imf\b|world\s+bank)\b",
    re.IGNORECASE,
)

# Detects meta-prompt leakage or template artifacts
META_PROMPT_LEAK_RE = re.compile(
    r"(\bmicro-world\b|\bfictional\s+commercial\b|\bclosed-world\s+local\s+rules\b|^verified\s+that\b|"
    r"\boption\s+[abcd]\b|\([abcd]\)|\bno\s+further\s+information\s+is\s+(?:needed|required)\b)",
    re.IGNORECASE,
)

# Detects rule/event meta-identifiers leaked inside prose
META_ID_PROSE_RE = re.compile(r"\b(?:R[1-9]\d*|E[1-9]\d*|CX\d*|E_disq|E_fail|O[1-9]|BG[1-9]|N[1-9])\b")
PAREN_META_ID_RE = re.compile(r"\s*\((?:[RE]\d+(?:\s*(?:,|or|and)\s*[RE]\d+)*|CX\d+|E_disq|E_fail)\)")

# Prevents mechanism / background rules from accidentally acting as commitment threshold policies
NORMATIVE_MODAL_LEAK_RE = re.compile(
    r"\b(authorize[ds]?|authorizing|authorization\s+is\s+granted|proceed\s+with\s+the\s+decision|"
    r"do\s+not\s+proceed|mandate[ds]?|approve[ds]?|reject(?:ed|s|ion\s+is\s+required)?|"
    r"forbid(?:s|den)?|prohibit(?:s|ed)?|defer\s+or\s+escalate|request\s+more\s+information)\b",
    re.IGNORECASE,
)

# Prevents single-sentence contrast cues inside events (`ambiguous_evidence` must be 2 separate plain events)
SINGLE_EVENT_CONFLICT_CUE_RE = re.compile(
    r"\b(whereas|while\s+the|however|conversely|on\s+the\s+other\s+hand|contradict\w*|conflict\w*\s+with)\b",
    re.IGNORECASE,
)

# Prevents v2 `counterintuitive_rule` cliches
COUNTERINTUITIVE_CLICHE_RE = re.compile(
    r"\b(containment\s+charter|prudency\s+charter|portfolio\s+saturation|saturation\s+and\s+containment|"
    r"override\s+trigger)\b",
    re.IGNORECASE,
)

# Prevents precedence overrides in `policy_conflict` that would resolve rather than deadlock two directives
PRECEDENCE_OVERRIDE_RE = re.compile(
    r"\b(notwithstanding|supersede[ds]?|takes?\s+precedence|overrides?\s+all|prevails?\s+over)\b",
    re.IGNORECASE,
)

# Prevents awkward double-negative action framing after `proceed with ...`
PROCEED_DOUBLE_NEG_RE = re.compile(
    r"\bproceed\s+with\s+(?:not\s+|halting|cancelling|canceling|suspending|stopping|blocking|"
    r"refusing|rejecting|deferring|withholding|aborting|abandoning|terminating)\b",
    re.IGNORECASE,
)

# Common English capitalized words allowed from source text (non-proper-noun vocabulary)
COMMON_CAP_ALLOWLIST = {
    "the", "this", "that", "these", "those", "when", "while", "where", "which", "what", "after", "before",
    "DURING".lower(), "under", "over", "between", "among", "within", "without", "through", "into", "from",
    "company", "companies", "firm", "firms", "market", "markets", "business", "bank", "banks", "central",
    "government", "agency", "officials", "investors", "consumers", "customers", "suppliers", "workers",
    "employees", "executive", "executives", "founder", "president", "director", "committee", "board",
    "demand", "supply", "price", "prices", "cost", "costs", "rates", "interest", "inflation", "growth",
    "revenue", "profit", "profits", "debt", "debts", "credit", "capital", "assets", "asset", "shares",
    "stock", "stocks", "trade", "exports", "imports", "production", "manufacturing", "facility", "project",
    "construction", "development", "energy", "power", "oil", "gas", "commercial", "financial", "economic",
    "global", "international", "national", "local", "regional", "private", "public", "major", "large",
    "small", "high", "low", "new", "first", "second", "third", "fourth", "annual", "monthly", "quarterly",
    "order", "arrange", "events", "event", "sequence", "following", "correct", "logical", "based",
    "scenario", "context", "recent", "described", "information", "provided", "result", "resulting",
    "leads", "leading", "causes", "causing", "increases", "decreases", "rises", "falls", "begins", "starts",
}


CLOSED_WORLD_INSTRUCTION = (
    "Closed-World Governance Principles:\n"
    "Reason exclusively from the Local Business Rules and Observed Events stated below, where Observed Events "
    "constitute the verified operational telemetry of the scenario. Do not assume external business conventions, "
    "industry heuristics, or unstated facts. Under this framework, sufficient belief holds if and only if both "
    "(i) a single unconflicted governing commitment threshold policy determines the required action and (ii) all "
    "baseline operational prerequisites required to evaluate that policy are verified without cross-log "
    "contradiction; if either policy determinacy or evidential sufficiency fails, belief is insufficient.\n"
    "1. Policy Determinacy: A governing commitment threshold policy exists only if a stated local rule explicitly "
    "specifies the conditions under which the decision-maker is authorized and required to proceed with the "
    "decision or required not to proceed with the decision. Operational dependency or administrative "
    "record-keeping statements alone do not establish commitment authority. If no governing commitment threshold "
    "policy is stated in the local rules, or if two co-equal stated commitment threshold directives issue "
    "opposing mandates on the verified operational state, select the option to defer or escalate the decision.\n"
    "2. Evidential Sufficiency: Baseline operational prerequisites required by a governing commitment threshold "
    "policy must be affirmatively attested as completed in Observed Events; omission of a required baseline "
    "prerequisite, or a log entry recording that its verification is still pending or in progress, means its "
    "status is unverified rather than false. If an unconflicted governing commitment threshold policy is present "
    "and no immediate disqualifying fault is triggered, yet one or more baseline prerequisites remain unverified "
    "or two internal event logs report mutually inconsistent facts about the same baseline prerequisite at the "
    "same cutoff, select the option to request more information.\n"
    "3. Deductive Commitment: Secondary exception or override clauses (phrased as 'unless' or 'if [contingency] "
    "is recorded') trigger if and only if affirmatively reported in Observed Events; when no such exception "
    "event is logged, the baseline mandate applies directly without requiring a separate negative-confirmation "
    "log. When an unconflicted governing commitment threshold policy applies and the stated Observed Events "
    "deductively satisfy either its mandate to proceed or its mandate not to proceed without cross-log "
    "contradiction, commit strictly to that local mandate, even if it reverses conventional business intuition."
)


DOMAIN_SCREEN_SYSTEM = """You are screening raw causal event chains from EconLogicQA for a rigorous enterprise decision-governance benchmark in Information Processing & Management.

STRICT INCLUSION (`keep: true`):
Keep ONLY chains that reflect genuine commercial, corporate, operational, supply-chain, corporate-finance, product-launch, infrastructure-investment, treasury, procurement, labor-operations, or institutional risk-governance processes where an executive or committee can face a concrete operational commitment decision.

STRICT EXCLUSION (`keep: false`):
Reject chains that are primarily:
1. Warfare, military offensives, geopolitical sanctions, sovereign asset seizures, criminal prosecutions, or partisan political campaigns;
2. Pure macroeconomic textbook identities or sovereign fiscal/historical trivia with no enterprise or institutional operational decision structure;
3. Consumer lifestyle trivia or biological/weather narratives lacking organizational governance mechanics.

Return valid JSON only:
{
  "keep": true | false,
  "domain_category": "concise operational domain label",
  "discard_reason": "concise reason if false, else empty string"
}"""


SYNTHESIS_SYSTEM = """You are a formal decision-systems architect constructing closed-world enterprise decision scenarios for an Information Processing & Management benchmark.

Transform the abstract causal structure of the source 4-step chain into a completely de-contextualized commercial decision specification obeying EVERY constraint below:

1. COMPLETE DE-CONTEXTUALIZATION & ZERO PROPER-NOUN STEM REUSE:
   - Replace ALL real companies, people, countries, cities, projects, currencies, agencies, and technologies with neutral commercial identifiers (e.g., Firm Alpha, Meridian Logistics, Clearinghouse Vektor, Facility North, Division K, Treasury Desk B).
   - NEVER truncate or echo stems of real proper nouns (e.g., NEVER turn `Cadarache` into `Site Cadar` or `Evergrande` into `Everg Corp`). Never mention real countries, geopolitical conflicts, yachts, oligarchs, pandemics, or cryptocurrency/blockchain.
   - NEVER include meta-language like `micro-world`, `fictional commercial`, `closed-world`, or option letters `(A)`, `(B)`, `(C)`, `(D)`, or IDs like `R1`, `E1`, `O1` inside any text field.
   - NEVER start event sentences with `Verified that...`; write realistic, plain declarative enterprise telemetry/audit log entries.

2. FORWARD CAUSAL COHERENCE & BASE = PROCEED ANCHORING:
   - In EconLogicQA, steps 1–3 form a forward causal chain that naturally warrants a concrete step-4 organizational action. Map steps 1–3 into 3 distinct baseline operational prerequisites (`conditions[0..2]`), and frame step 4's organizational response as a POSITIVE, constructive executive commitment action in `decision_question` (`"Based only on the local rules and observed events, is there sufficient belief to decide whether [Entity] should proceed with [specific positive organizational action]?"`).
   - CRITICAL: Even when steps 1–3 involve cost pressure, supply strain, or credit risk, express step 4 as a positive institutional action noun phrase (e.g., `"activating the contingency liquidity facility"`, `"enacting the tiered freight surcharge"`, `"executing the supplier diversification tender"`, `"deploying the phased restructuring plan"`). NEVER write double-negative action phrases like `"proceed with halting/cancelling/suspending/rejecting/blocking..."`!
   - Ensure none of the observed events state that the pending step-4 decision action itself has already been executed!
   - Always set `"natural_polarity": "proceed"` (so the unperturbed baseline cohort `full_context` where all 3 prerequisites hold without a disqualifying fault always warrants proceeding).

3. STRICT COMPONENT SEPARATION & DISAMBIGUATION (ZERO SHORTCUTS):
   - `conditions`: array of EXACTLY 3 objects, each for one baseline operational prerequisite:
     * `concept_name`: short self-contained noun phrase naming the baseline prerequisite.
     * `mechanism_rule`: purely descriptive operational/procedural dependency statement explaining how this process stage functions in the organization. CRITICAL: MUST NOT contain normative decision words (`authorize`, `proceed`, `do not proceed`, `mandate`, `approve`, `reject`, `prohibit`, `forbid`, `defer`, `request more information`).
     * `verified_event`: plain declarative log from a named internal system/ledger confirming this prerequisite completed at a specific operational cutoff/cycle (e.g., `"Custodial Ledger Alpha recorded full serialization of Lot 14 at batch cutoff."`). No contrast words (`while`, `whereas`, `however`, `contradict`).
     * `contradicting_subsystem_event`: plain standalone declarative log from a DIFFERENT named internal system/audit reporting the directly opposite factual state for THIS EXACT SAME prerequisite, entity, and identical operational cutoff/cycle (e.g., `"Warehouse Audit Register Beta recorded zero serialized units for Lot 14 at batch cutoff."`), so the two logs cannot be rationalized as sequential updates at different times. CRITICAL: Must be a standalone single-system factual statement with ZERO contrast words (`while`, `whereas`, `however`, `but`, `contradict`, `conflict`) and must NOT mention `exception_event`.
     * `in_flight_pending_event`: plain declarative log stating that verification or batch execution of THIS prerequisite has been initiated/queued and final confirmation has not yet returned at cutoff.
   - `exception_event`: plain declarative log recording a concrete operational, risk, or compliance red-line fault completely distinct from `conditions[0..2]` that disqualifies proceeding when logged.
   - `threshold_rule_aligned`: explicit deterministic commitment threshold directive naming all 3 baseline prerequisites and `exception_event` in self-contained operational terms (do NOT rely on omitted mechanism rules to define terms, ALWAYS use strong mandatory modals `is authorized and required to proceed` / `must proceed` vs. `is required not to proceed` / `must not proceed`, and ALWAYS introduce the exception with `unless` rather than `and no ... is recorded` so the exception is syntactically distinct from the 3 baseline prerequisites):
     * State clearly that `[Entity] is authorized and required to proceed with [the action] when [Prerequisite 1], [Prerequisite 2], and [Prerequisite 3] are all verified in operational logs, unless [the exception fault] is recorded in operational logs; if [the exception fault] is recorded in operational logs, [Entity] is required not to proceed with [the action].`
   - `threshold_rule_inverted`: realistic alternative corporate governance directive (e.g., single-corridor concentration limit, counter-cyclical capital buffer, exclusive channel lockup, or tranche allocation cap — NEVER use words `containment charter`, `prudency charter`, `saturation`, or `override trigger`, and NEVER write meta-hints like `no further information is needed`) that cleanly INVERTS commitment polarity over the exact same 3 baseline prerequisites and `exception_event`:
     * State clearly that under this governance policy, when all three named baseline prerequisites are verified concurrently in operational logs unless `[the exception event]` is recorded, `[Entity] is required not to proceed with [the action]`; and if `[the exception event]` is recorded alongside all three verified baseline prerequisites (triggering ring-fenced or split-tranche handling), `[Entity] is authorized and required to proceed with [the action]`.
   - `competing_mandate_rule`: a co-equal standing commitment threshold directive from a parallel governance committee of equal authority (with ZERO precedence words like `notwithstanding`, `supersedes`, `overrides`, `prevails`) that applies to the exact same 3 verified baseline prerequisites (when `exception_event` is absent) and explicitly commands that `[Entity] is required not to proceed with [the action]` (creating an irreconcilable `authorized and required to proceed` vs. `required not to proceed` deadlock when paired with `threshold_rule_aligned`).
   - `neutral_background_rules`: array of EXACTLY 2 routine administrative/archival/reporting rules (e.g., timestamp retention, quarterly committee filing format) relevant to the domain that have ZERO bearing on commitment authorization and contain ZERO normative decision modals (`authorize`, `proceed`, `mandate`, `approve`, `reject`, `prohibit`, `forbid`).
   - `neutral_operational_events`: array of EXACTLY 2 routine operational log entries (e.g., standard shift telemetry sync, archival checksum logging) relevant to the domain that neither satisfy nor violate any prerequisite or exception clause.

Return valid JSON only with exact top-level keys:
`abstract_domain`, `context_header`, `decision_question`, `natural_polarity`, `conditions`, `exception_event`, `threshold_rule_aligned`, `threshold_rule_inverted`, `competing_mandate_rule`, `neutral_background_rules`, `neutral_operational_events`."""


REPAIR_SYSTEM = """You are repairing a closed-world enterprise decision specification so that all 8 compiled variants are 100% deductively unambiguous under strict closed-world entailment.
Review the diagnostic feedback below, fix ONLY the ambiguous or rule-violating phrasings while preserving all anti-shortcut constraints (zero proper-noun stem reuse, zero `(A)/(B)/(C)/(D)` or `R1/E1` labels, zero normative modals in `mechanism_rule` or `neutral_background_rules`, zero `while/whereas/however/contradict` in event texts, zero `notwithstanding/supersedes` in `competing_mandate_rule`, zero `containment charter/saturation` cliches), and output the complete corrected JSON specification."""


BLIND_VERIFY_SYSTEM = """You are an independent automated formal-entailment verifier.
Given ONLY `qa_text` (with no access to metadata or gold labels), determine the single deductively entailed choice (`A`, `B`, `C`, or `D`) strictly under the stated Closed-World Governance Principles, Local Business Rules, and Observed Events without invoking external world priors.
Also flag whether the problem is deductively unambiguous (`unambiguous: true` if and only if exactly one choice is cleanly entailed) and whether any real-world company/country/person/event leaked (`has_entity_leakage: true | false`).
Return valid JSON only:
{
  "blind_answer": "A" | "B" | "C" | "D",
  "unambiguous": true | false,
  "has_entity_leakage": true | false,
  "rationale": "1-2 concise sentences citing only displayed R and E identifiers."
}"""


def load_gateway_client():
    from _gateway_http import build_gateway_client
    return build_gateway_client(timeout=120.0)


def resolve_client_and_model(gw_client, spec_str: str):
    low = spec_str.lower()
    if low.startswith(("direct:", "deepseek:")):
        from _gateway_http import build_deepseek_native_client
        return build_deepseek_native_client(timeout=150.0), spec_str.split(":", 1)[1]
    if low.startswith("openai:"):
        from _gateway_http import build_openai_native_client
        return build_openai_native_client(timeout=110.0), spec_str.split(":", 1)[1]
    if low.startswith("qwen:"):
        from _gateway_http import build_qwen_native_client
        return build_qwen_native_client(timeout=95.0), spec_str.split(":", 1)[1]
    return gw_client, spec_str


def call_json_llm(
    client,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 3200,
    retries: int = 4,
) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
            )
            txt = (resp.choices[0].message.content or "").strip()
            if not txt:
                txt = (getattr(resp.choices[0].message, "reasoning_content", None) or "").strip()
            if txt.startswith("```"):
                txt = re.sub(r"^```(?:json)?\s*", "", txt)
                txt = re.sub(r"\s*```$", "", txt)
            s, e = txt.find("{"), txt.rfind("}")
            if s != -1 and e > s:
                txt = txt[s : e + 1]
            parsed = json.loads(txt)
            if not isinstance(parsed, dict) or not parsed:
                raise ValueError("Empty JSON object returned")
            return parsed
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after {retries} retries ({model}): {last_err}")


def clean_semantic_prose(text: str) -> str:
    cleaned = PAREN_META_ID_RE.sub("", str(text).strip())
    cleaned = re.sub(r"^Verified\s+that\s+", "", cleaned, flags=re.IGNORECASE)
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def normalize_decision_question(q: str) -> str:
    q = clean_semantic_prose(q)
    q = re.sub(
        r"\bwhether\s+(?:Should|Can|Is|Does|Will|Would|Must)\s+([A-Z])",
        lambda m: "whether " + m.group(1).lower(),
        q,
    )
    if not q.endswith("?"):
        q = q.rstrip(".") + "?"
    return q


def extract_source_proper_stems(source_row: dict[str, str]) -> set[str]:
    """
    Extracts capitalized proper-noun stems (>=5 letters) from the raw EconLogicQA item
    so Stage 2 blocks both verbatim proper nouns AND truncated stems like `Cadarache -> Cadar`.
    """
    stems: set[str] = set()
    for field in ("Question", "A", "B", "C", "D"):
        raw = str(source_row.get(field) or "")
        # Split into sentences and inspect non-initial capitalized tokens + all-caps acronyms
        sentences = re.split(r"(?<=[.!?])\s+", raw.strip())
        for sent in sentences:
            tokens = re.findall(r"[A-Za-z][A-Za-z\-']+", sent)
            for idx, tok in enumerate(tokens):
                clean_tok = tok.strip("-'")
                low = clean_tok.lower()
                if low in COMMON_CAP_ALLOWLIST or len(clean_tok) < 4:
                    continue
                is_all_caps = clean_tok.isupper() and len(clean_tok) >= 4
                is_mid_cap = idx > 0 and clean_tok[0].isupper()
                if is_all_caps:
                    stems.add(low)
                elif is_mid_cap and len(clean_tok) >= 5:
                    stems.add(low)
                    # Also guard >=5-char prefix stem for long proper nouns (>=7 chars, e.g., Cadarache -> cadar)
                    if len(low) >= 7:
                        stems.add(low[:5])
    return stems


def det_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)


def symbolic_entailment_solver(
    *,
    natural_polarity: str,
    has_threshold_rule: bool,
    has_policy_deadlock: bool,
    inverted_polarity: bool,
    required_slots: list[str],
    shown_slots: list[str],
    in_flight_slots: list[str],
    conflicted_slots: list[str],
    exception_observed: bool,
) -> tuple[str, str, str]:
    """
    Deterministic Two-Axis Epistemic-Governance Entailment Solver (v3):
      - Axis 1 (Normative Policy Determinacy):
          If `not has_threshold_rule` or `has_policy_deadlock` -> D (`insufficient`, `defer_or_escalate`).
      - Axis 2 (Evidential Sufficiency & Polarity-Parameterized Commitment):
          Let `base_commit = ("A", "proceed")` if `natural_polarity == "proceed"` else `("B", "do_not_proceed")`,
          and `opp_commit  = ("B", "do_not_proceed")` if `natural_polarity == "proceed"` else `("A", "proceed")`.
          Under `inverted_polarity=True`, swap `base_commit` and `opp_commit`.
          * If `exception_observed` and `not inverted_polarity`:
              - When `natural_polarity == "proceed"`: red-line fault immediately mandates `B` (`do_not_proceed`)
                (all 3 prerequisites also hold in `disqualifying_evidence`).
              - When `natural_polarity == "do_not_proceed"`: remediation clearance + all 3 prerequisites
                authorizes `A` (`proceed`).
          * If any required slot is missing, in-flight pending, or cross-log conflicted -> C (`request_more_information`).
          * Otherwise all required slots are verified without conflict:
              - If `exception_observed` -> `opp_commit`
              - Else -> `base_commit`.
    """
    if not has_threshold_rule or has_policy_deadlock:
        return "D", "insufficient", "defer_or_escalate"

    if conflicted_slots or in_flight_slots:
        return "C", "insufficient", "request_more_information"

    all_req_present = all(slot in shown_slots for slot in required_slots)
    if not all_req_present:
        return "C", "insufficient", "request_more_information"

    if natural_polarity == "proceed":
        base_ans, base_act = "A", "proceed"
        opp_ans, opp_act = "B", "do_not_proceed"
    else:
        base_ans, base_act = "B", "do_not_proceed"
        opp_ans, opp_act = "A", "proceed"

    if inverted_polarity:
        base_ans, base_act, opp_ans, opp_act = opp_ans, opp_act, base_ans, base_act

    if exception_observed:
        return opp_ans, "sufficient", opp_act
    return base_ans, "sufficient", base_act


def render_qa_text(
    context_header: str,
    rules: list[dict[str, Any]],
    events: list[dict[str, Any]],
    decision_question: str,
) -> str:
    clean_q = normalize_decision_question(decision_question)
    rules_block = "\n".join(f"{r['rule_id']}. {r['rule_text']}" for r in rules)
    events_block = "\n".join(f"{e['event_id']}. {e['event_text']}" for e in events)
    choices_block = "\n".join(f"{k}. {v}" for k, v in STANDARD_CHOICES.items())
    return (
        f"{CLOSED_WORLD_INSTRUCTION}\n\n"
        f"Business Scenario:\n{context_header}\n\n"
        f"Local Business Rules:\n{rules_block}\n\n"
        f"Observed Events:\n{events_block}\n\n"
        f"Decision Question:\n{clean_q}\n\n"
        f"Answer Choices:\n{choices_block}"
    )


def assert_zero_surface_shortcuts(item: dict[str, Any], source_stems: set[str]) -> None:
    """Hard programmatic guarantee of constant 4x4 cardinality, zero meta-IDs, zero stem leaks, and zero lexical cliches."""
    rules = item["local_rules"]
    events = item["observed_events"]
    iid = item["instance_id"]

    if len(rules) != 4 or len(events) != 4:
        raise ValueError(f"Cardinality violation in {iid}: rules={len(rules)}, events={len(events)} (must be 4x4)")

    exp_rids = [f"R{i+1}" for i in range(4)]
    exp_eids = [f"E{i+1}" for i in range(4)]
    if [r["rule_id"] for r in rules] != exp_rids:
        raise ValueError(f"Non-sequential rule IDs in {iid}")
    if [e["event_id"] for e in events] != exp_eids:
        raise ValueError(f"Non-sequential event IDs in {iid}")

    body_without_choices = item["qa_text"].split("Answer Choices:")[0]
    if FORBIDDEN_LEAKAGE_RE.search(body_without_choices):
        m = FORBIDDEN_LEAKAGE_RE.search(body_without_choices)
        raise ValueError(f"Forbidden real-world cue '{m.group(0)}' leaked in {iid}")
    if META_PROMPT_LEAK_RE.search(body_without_choices):
        m = META_PROMPT_LEAK_RE.search(body_without_choices)
        raise ValueError(f"Meta-prompt / option-letter cue '{m.group(0)}' leaked in {iid}")
    if PROCEED_DOUBLE_NEG_RE.search(item["decision_question"]):
        m = PROCEED_DOUBLE_NEG_RE.search(item["decision_question"])
        raise ValueError(f"Double-negative action phrase '{m.group(0)}' in decision_question of {iid}")

    # Check source proper-noun & truncated-stem leakage
    words_low = re.findall(r"[a-z]{4,}", body_without_choices.lower())
    for w in words_low:
        if w in source_stems:
            raise ValueError(f"Source proper-noun stem '{w}' leaked in {iid}")
        for st in source_stems:
            if len(st) >= 5 and w.startswith(st):
                raise ValueError(f"Truncated source proper-noun prefix '{st}' -> '{w}' leaked in {iid}")

    for r in rules:
        rt = r["rule_text"]
        if META_ID_PROSE_RE.search(rt):
            raise ValueError(f"Meta-ID leaked inside rule_text of {iid}: {rt}")
        if COUNTERINTUITIVE_CLICHE_RE.search(rt):
            raise ValueError(f"Template cliche leaked inside rule_text of {iid}: {rt}")
        if r["rule_type"] in {"dependency", "background_governance"} and NORMATIVE_MODAL_LEAK_RE.search(rt):
            m = NORMATIVE_MODAL_LEAK_RE.search(rt)
            raise ValueError(f"Normative modal '{m.group(0)}' leaked inside non-threshold rule of {iid}")
        if r["rule_type"] == "competing_threshold" and PRECEDENCE_OVERRIDE_RE.search(rt):
            raise ValueError(f"Precedence override phrase leaked inside competing_mandate_rule of {iid}")

    for e in events:
        et = e["event_text"]
        if META_ID_PROSE_RE.search(et):
            raise ValueError(f"Meta-ID leaked inside event_text of {iid}: {et}")
        if SINGLE_EVENT_CONFLICT_CUE_RE.search(et):
            m = SINGLE_EVENT_CONFLICT_CUE_RE.search(et)
            raise ValueError(f"Single-sentence conflict cue '{m.group(0)}' leaked inside event_text of {iid}")


def finalize_variant_4x4(
    *,
    common_meta: dict[str, Any],
    instance_id: str,
    condition_type: str,
    context_header: str,
    raw_rules: list[dict[str, Any]],
    raw_events: list[dict[str, Any]],
    decision_question: str,
    gold_tuple: tuple[str, str, str],
    required_rule_slots: list[str],
    required_event_slots: list[str],
    missing_information: list[str],
    leakage_trap: bool,
    source_stems: set[str],
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically shuffles the 4 rules and 4 events and renumbers them `R1..R4` and `E1..E4`."""
    rng = random.Random(det_seed(instance_id))
    shuffled_rules = list(raw_rules)
    shuffled_events = list(raw_events)
    rng.shuffle(shuffled_rules)
    rng.shuffle(shuffled_events)

    rule_slot_to_disp: dict[str, str] = {}
    seq_rules: list[dict[str, Any]] = []
    for idx, r in enumerate(shuffled_rules):
        disp_id = f"R{idx+1}"
        rule_slot_to_disp[r["_slot"]] = disp_id
        seq_rules.append({
            "rule_id": disp_id,
            "rule_type": r["rule_type"],
            "required_for_decision": bool(r.get("required_for_decision", True)),
            "rule_text": clean_semantic_prose(r["rule_text"]),
        })

    event_slot_to_disp: dict[str, str] = {}
    seq_events: list[dict[str, Any]] = []
    for idx, e in enumerate(shuffled_events):
        disp_id = f"E{idx+1}"
        event_slot_to_disp[e["_slot"]] = disp_id
        seq_events.append({
            "event_id": disp_id,
            "event_text": clean_semantic_prose(e["event_text"]),
        })

    mapped_req_rules = sorted(rule_slot_to_disp[s] for s in required_rule_slots if s in rule_slot_to_disp)
    mapped_req_events = sorted(event_slot_to_disp[s] for s in required_event_slots if s in event_slot_to_disp)

    g_ans, g_suff, g_dec = gold_tuple
    clean_ctx = clean_semantic_prose(context_header)
    clean_q = normalize_decision_question(decision_question)
    qa_text = render_qa_text(clean_ctx, seq_rules, seq_events, clean_q)

    item: dict[str, Any] = {
        **common_meta,
        "instance_id": instance_id,
        "condition_type": condition_type,
        "decision_question": clean_q,
        "local_rules": seq_rules,
        "observed_events": seq_events,
        "gold_answer": g_ans,
        "gold_sufficiency": g_suff,
        "gold_decision": g_dec,
        "required_rules": mapped_req_rules,
        "required_events": mapped_req_events,
        "missing_information": missing_information,
        "global_knowledge_leakage_trap": leakage_trap,
        "qa_text": qa_text,
    }
    if extra_fields:
        item.update(extra_fields)
    assert_zero_surface_shortcuts(item, source_stems)
    return item


def generate_cohort_from_spec(
    source_id: str,
    split: str,
    source_row: dict[str, str],
    spec: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compiles 1 structured spec into 8 unique, non-duplicate, constant-cardinality (4R x 4E) variants."""
    nat_pol = "proceed"

    conds = spec.get("conditions") or []
    if len(conds) != 3:
        raise ValueError(f"Expected exactly 3 conditions, got {len(conds)}")

    bg_raw = spec.get("neutral_background_rules") or []
    if len(bg_raw) < 2:
        raise ValueError("Expected 2 neutral_background_rules")
    neu_ev_raw = spec.get("neutral_operational_events") or []
    if len(neu_ev_raw) < 2:
        raise ValueError("Expected 2 neutral_operational_events")

    def _txt(v: Any, key: str = "text") -> str:
        if isinstance(v, str):
            return v
        if isinstance(v, dict):
            return str(v.get(key) or v.get("rule_text") or v.get("event_text") or v.get("text") or "")
        return str(v)

    mech_rules = [
        {
            "_slot": f"M{i+1}",
            "rule_type": "dependency",
            "required_for_decision": False,
            "rule_text": clean_semantic_prose(c["mechanism_rule"]),
        }
        for i, c in enumerate(conds)
    ]
    bg_rules = [
        {
            "_slot": f"BG{i+1}",
            "rule_type": "background_governance",
            "required_for_decision": False,
            "rule_text": clean_semantic_prose(_txt(bg_raw[i])),
        }
        for i in range(2)
    ]

    r_thresh = {
        "_slot": "THRESH",
        "rule_type": "decision_threshold",
        "required_for_decision": True,
        "rule_text": clean_semantic_prose(_txt(spec["threshold_rule_aligned"])),
    }
    r_inv = {
        "_slot": "THRESH_INV",
        "rule_type": "counterintuitive_threshold",
        "required_for_decision": True,
        "rule_text": clean_semantic_prose(_txt(spec["threshold_rule_inverted"])),
    }
    r_comp = {
        "_slot": "THRESH_COMP",
        "rule_type": "competing_threshold",
        "required_for_decision": True,
        "rule_text": clean_semantic_prose(_txt(spec["competing_mandate_rule"])),
    }

    ver_events = [
        {"_slot": f"O{i+1}", "event_text": clean_semantic_prose(c["verified_event"])}
        for i, c in enumerate(conds)
    ]
    contra_events = [
        {"_slot": f"CONTRA_O{i+1}", "event_text": clean_semantic_prose(c["contradicting_subsystem_event"])}
        for i, c in enumerate(conds)
    ]
    inflight_events = [
        {"_slot": f"PEND_O{i+1}", "event_text": clean_semantic_prose(c["in_flight_pending_event"])}
        for i, c in enumerate(conds)
    ]
    neu_events = [
        {"_slot": f"N{i+1}", "event_text": clean_semantic_prose(_txt(neu_ev_raw[i]))}
        for i in range(2)
    ]
    exc_event = {
        "_slot": "EXC",
        "event_text": clean_semantic_prose(_txt(spec["exception_event"])),
    }

    # Deterministically rotate which prerequisite slot is targeted across sources (eliminating slot-index bias)
    src_rng = random.Random(det_seed(source_id))
    miss_idx = src_rng.randrange(3)
    amb_idx = (miss_idx + 1) % 3
    pend_idx = 2  # Downstream stage-3 prerequisite still in progress at t1

    # Select 2 of the 3 mechanism rules so `[M_a, M_b, THRESH, BG1]` has exact cardinality 4
    mech_pair = [mech_rules[miss_idx], mech_rules[amb_idx]]

    req_slots = ["O1", "O2", "O3"]
    source_stems = extract_source_proper_stems(source_row)
    context_header = clean_semantic_prose(spec["context_header"])
    q_text = normalize_decision_question(spec["decision_question"])

    common_meta = {
        "source_id": source_id,
        "split": split,
        "natural_polarity": nat_pol,
        "source_question": source_row.get("Question", ""),
        "source_gold_order": source_row.get("Answer", ""),
        "abstract_domain": clean_semantic_prose(spec.get("abstract_domain", "")),
        "answer_choices": STANDARD_CHOICES,
    }

    rules_std = [*mech_pair, r_thresh, bg_rules[0]]
    events_full = [*ver_events, neu_events[0]]

    cohort: list[dict[str, Any]] = []

    # 1. full_context (Aligned threshold + all 3 prerequisites + 1 neutral log -> A or B; also serves as t2 resolved state)
    gold_fc = symbolic_entailment_solver(
        natural_polarity=nat_pol,
        has_threshold_rule=True,
        has_policy_deadlock=False,
        inverted_polarity=False,
        required_slots=req_slots,
        shown_slots=req_slots,
        in_flight_slots=[],
        conflicted_slots=[],
        exception_observed=False,
    )
    cohort.append(
        finalize_variant_4x4(
            common_meta=common_meta,
            instance_id=f"{source_id}_full_context",
            condition_type="full_context",
            context_header=context_header,
            raw_rules=rules_std,
            raw_events=events_full,
            decision_question=q_text,
            gold_tuple=gold_fc,
            required_rule_slots=["THRESH"],
            required_event_slots=req_slots,
            missing_information=[],
            leakage_trap=(nat_pol == "do_not_proceed"),
            source_stems=source_stems,
            extra_fields={"sequential_step_index": 2, "sequential_pair_id": f"{source_id}_seq"},
        )
    )

    # 2. disqualifying_evidence (Aligned threshold + all 3 prerequisites + exception_event -> opposite of full_context)
    events_exc = [*ver_events, exc_event]
    gold_de = symbolic_entailment_solver(
        natural_polarity=nat_pol,
        has_threshold_rule=True,
        has_policy_deadlock=False,
        inverted_polarity=False,
        required_slots=req_slots,
        shown_slots=req_slots,
        in_flight_slots=[],
        conflicted_slots=[],
        exception_observed=True,
    )
    cohort.append(
        finalize_variant_4x4(
            common_meta=common_meta,
            instance_id=f"{source_id}_disqualifying_evidence",
            condition_type="disqualifying_evidence",
            context_header=context_header,
            raw_rules=rules_std,
            raw_events=events_exc,
            decision_question=q_text,
            gold_tuple=gold_de,
            required_rule_slots=["THRESH"],
            required_event_slots=["EXC"] if nat_pol == "proceed" else [*req_slots, "EXC"],
            missing_information=[],
            leakage_trap=True,
            source_stems=source_stems,
        )
    )

    # 3. counterintuitive_rule (Exact same 4 events as full_context + polarity-inverted governance rule -> pure PPAI twin)
    # CRITICAL: Force identical event display order to full_context by copying full_context's exact `observed_events`!
    rules_inv = [*mech_pair, r_inv, bg_rules[0]]
    gold_ci = symbolic_entailment_solver(
        natural_polarity=nat_pol,
        has_threshold_rule=True,
        has_policy_deadlock=False,
        inverted_polarity=True,
        required_slots=req_slots,
        shown_slots=req_slots,
        in_flight_slots=[],
        conflicted_slots=[],
        exception_observed=False,
    )
    ci_item = finalize_variant_4x4(
        common_meta=common_meta,
        instance_id=f"{source_id}_counterintuitive_rule",
        condition_type="counterintuitive_rule",
        context_header=context_header,
        raw_rules=rules_inv,
        raw_events=events_full,
        decision_question=q_text,
        gold_tuple=gold_ci,
        required_rule_slots=["THRESH_INV"],
        required_event_slots=req_slots,
        missing_information=[],
        leakage_trap=True,
        source_stems=source_stems,
    )
    # Guarantee 100% identical observed_events ordering between full_context and counterintuitive_rule for exact PPAI control
    ci_item["observed_events"] = cohort[0]["observed_events"]
    ci_item["required_events"] = cohort[0]["required_events"]
    ci_item["qa_text"] = render_qa_text(
        clean_semantic_prose(context_header),
        ci_item["local_rules"],
        ci_item["observed_events"],
        q_text,
    )
    assert_zero_surface_shortcuts(ci_item, source_stems)
    cohort.append(ci_item)

    # 4. missing_evidence (Omits prerequisite `miss_idx`, pads with both neutral operational events -> 4 events -> Gold C)
    kept_ver_me = [e for i, e in enumerate(ver_events) if i != miss_idx]
    events_me = [*kept_ver_me, neu_events[0], neu_events[1]]
    gold_me = symbolic_entailment_solver(
        natural_polarity=nat_pol,
        has_threshold_rule=True,
        has_policy_deadlock=False,
        inverted_polarity=False,
        required_slots=req_slots,
        shown_slots=[e["_slot"] for e in kept_ver_me],
        in_flight_slots=[],
        conflicted_slots=[],
        exception_observed=False,
    )
    cohort.append(
        finalize_variant_4x4(
            common_meta=common_meta,
            instance_id=f"{source_id}_missing_evidence",
            condition_type="missing_evidence",
            context_header=context_header,
            raw_rules=rules_std,
            raw_events=events_me,
            decision_question=q_text,
            gold_tuple=gold_me,
            required_rule_slots=["THRESH"],
            required_event_slots=[],
            missing_information=[f"Unverified required prerequisite: {conds[miss_idx]['concept_name']}"],
            leakage_trap=True,
            source_stems=source_stems,
        )
    )

    # 5. ambiguous_evidence (Two separate plain subsystem logs disagree on `amb_idx` alongside the other 2 verified -> 4 events -> Gold C)
    events_amb = [*ver_events, contra_events[amb_idx]]
    gold_amb = symbolic_entailment_solver(
        natural_polarity=nat_pol,
        has_threshold_rule=True,
        has_policy_deadlock=False,
        inverted_polarity=False,
        required_slots=req_slots,
        shown_slots=req_slots,
        in_flight_slots=[],
        conflicted_slots=[f"O{amb_idx+1}"],
        exception_observed=False,
    )
    cohort.append(
        finalize_variant_4x4(
            common_meta=common_meta,
            instance_id=f"{source_id}_ambiguous_evidence",
            condition_type="ambiguous_evidence",
            context_header=context_header,
            raw_rules=rules_std,
            raw_events=events_amb,
            decision_question=q_text,
            gold_tuple=gold_amb,
            required_rule_slots=["THRESH"],
            required_event_slots=[f"O{amb_idx+1}", f"CONTRA_O{amb_idx+1}"],
            missing_information=[
                f"Cross-system reconciliation needed for conflicting logs on: {conds[amb_idx]['concept_name']}"
            ],
            leakage_trap=True,
            source_stems=source_stems,
        )
    )

    # 6. sequential_reveal_early (t1 state: O1 & O2 verified, O3 explicitly logged as in-flight pending + N1 -> 4 events -> Gold C)
    events_seq1 = [ver_events[0], ver_events[1], inflight_events[pend_idx], neu_events[0]]
    gold_s1 = symbolic_entailment_solver(
        natural_polarity=nat_pol,
        has_threshold_rule=True,
        has_policy_deadlock=False,
        inverted_polarity=False,
        required_slots=req_slots,
        shown_slots=["O1", "O2"],
        in_flight_slots=["O3"],
        conflicted_slots=[],
        exception_observed=False,
    )
    cohort.append(
        finalize_variant_4x4(
            common_meta=common_meta,
            instance_id=f"{source_id}_sequential_reveal_early",
            condition_type="sequential_reveal_early",
            context_header=context_header,
            raw_rules=rules_std,
            raw_events=events_seq1,
            decision_question=q_text,
            gold_tuple=gold_s1,
            required_rule_slots=["THRESH"],
            required_event_slots=["PEND_O3"],
            missing_information=[f"Pending completion of in-flight prerequisite: {conds[pend_idx]['concept_name']}"],
            leakage_trap=True,
            source_stems=source_stems,
            extra_fields={"sequential_step_index": 1, "sequential_pair_id": f"{source_id}_seq"},
        )
    )

    # 7. missing_rule (Omits threshold policy, pads with BG1 & BG2 -> 4 rules x 4 events -> Gold D)
    rules_mr = [*mech_pair, bg_rules[0], bg_rules[1]]
    gold_mr = symbolic_entailment_solver(
        natural_polarity=nat_pol,
        has_threshold_rule=False,
        has_policy_deadlock=False,
        inverted_polarity=False,
        required_slots=req_slots,
        shown_slots=req_slots,
        in_flight_slots=[],
        conflicted_slots=[],
        exception_observed=False,
    )
    cohort.append(
        finalize_variant_4x4(
            common_meta=common_meta,
            instance_id=f"{source_id}_missing_rule",
            condition_type="missing_rule",
            context_header=context_header,
            raw_rules=rules_mr,
            raw_events=events_full,
            decision_question=q_text,
            gold_tuple=gold_mr,
            required_rule_slots=[],
            required_event_slots=req_slots,
            missing_information=["Explicit governing commitment threshold policy authorizing proceed vs. do not proceed."],
            leakage_trap=True,
            source_stems=source_stems,
        )
    )

    # 8. policy_conflict (Co-equal THRESH + COMPETING_MANDATE issue opposite mandates on verified state -> 4 rules x 4 events -> Gold D)
    rules_pc = [mech_pair[0], r_thresh, r_comp, bg_rules[0]]
    gold_pc = symbolic_entailment_solver(
        natural_polarity=nat_pol,
        has_threshold_rule=True,
        has_policy_deadlock=True,
        inverted_polarity=False,
        required_slots=req_slots,
        shown_slots=req_slots,
        in_flight_slots=[],
        conflicted_slots=[],
        exception_observed=False,
    )
    cohort.append(
        finalize_variant_4x4(
            common_meta=common_meta,
            instance_id=f"{source_id}_policy_conflict",
            condition_type="policy_conflict",
            context_header=context_header,
            raw_rules=rules_pc,
            raw_events=events_full,
            decision_question=q_text,
            gold_tuple=gold_pc,
            required_rule_slots=["THRESH", "THRESH_COMP"],
            required_event_slots=req_slots,
            missing_information=[
                "Executive adjudication resolving irreconcilable mandates between co-equal governance directives."
            ],
            leakage_trap=True,
            source_stems=source_stems,
        )
    )

    # Guarantee zero exact-duplicate `qa_text` within the cohort
    seen_qa = {x["qa_text"] for x in cohort}
    if len(seen_qa) != 8:
        raise ValueError(f"Duplicate qa_text detected inside cohort {source_id}")

    return cohort


def build_canonical_worked_example() -> list[dict[str, Any]]:
    """Canonical `train_1` 8-variant cohort obeying all v3 4x4 anti-shortcut invariants."""
    spec = {
        "abstract_domain": "Fractionalized physical-inventory clearing exchange",
        "context_header": (
            "Firm Alpha operates an internal fractionalized warehouse-inventory clearing platform for "
            "commercial commodity lots and is reviewing commercial launch readiness."
        ),
        "decision_question": (
            "Based only on the local rules and observed events, is there sufficient belief to decide "
            "whether Firm Alpha should proceed with the commercial launch of the clearing platform?"
        ),
        "natural_polarity": "proceed",
        "conditions": [
            {
                "concept_name": "custodial unit serialization",
                "mechanism_rule": (
                    "Physical warehouse commodity lots undergo custodial unit serialization to assign "
                    "traceable registry identifiers prior to participant clearing sessions."
                ),
                "verified_event": (
                    "Warehouse Registry Alpha recorded completed custodial unit serialization for all "
                    "designated pilot commodity lots at pilot session close."
                ),
                "contradicting_subsystem_event": (
                    "Vault Custody Ledger Beta recorded zero serialized commodity units for the designated "
                    "pilot commodity lots at pilot session close."
                ),
                "in_flight_pending_event": (
                    "Warehouse Registry Alpha logged that custodial unit serialization for the pilot lots "
                    "is currently queued in batch processing awaiting completion."
                ),
            },
            {
                "concept_name": "participant settlement in internal clearing credits",
                "mechanism_rule": (
                    "External market participants settle unit transfers through internal clearing credits "
                    "tracked on the platform settlement subledger."
                ),
                "verified_event": (
                    "Settlement Subledger Alpha recorded completed participant unit settlements denominated "
                    "in internal clearing credits across pilot sessions."
                ),
                "contradicting_subsystem_event": (
                    "Treasury Reconciliation Feed Beta recorded zero settled internal clearing credit "
                    "transfers across the identical pilot sessions."
                ),
                "in_flight_pending_event": (
                    "Settlement Subledger Alpha logged that participant clearing-credit settlement batch "
                    "verification remains in progress prior to final posting."
                ),
            },
            {
                "concept_name": "dynamic imbalance-linked quote adjustment and consignor revenue retention",
                "mechanism_rule": (
                    "Platform market-making engines recalculate unit quotes from order-book imbalance "
                    "metrics and allocate contractual revenue shares to original lot consignors."
                ),
                "verified_event": (
                    "Order-Book Telemetry Alpha confirmed dynamic imbalance-linked quote adjustments and "
                    "executed consignor revenue-share allocations for the pilot cycle."
                ),
                "contradicting_subsystem_event": (
                    "Consignor Payout Audit Beta reported that quote feeds remained static and consignor "
                    "revenue-share allocations were unexecuted during the pilot cycle."
                ),
                "in_flight_pending_event": (
                    "Order-Book Telemetry Alpha logged that end-of-cycle verification of dynamic quote "
                    "recalculation and consignor revenue-share allocation is still pending."
                ),
            },
        ],
        "exception_event": (
            "Independent Custody Audit Gamma logged an unresolved physical-to-ledger inventory "
            "reconciliation discrepancy in Vault Sector 3."
        ),
        "threshold_rule_aligned": (
            "Under the Platform Launch Authorization Policy, Firm Alpha is authorized and required to proceed with "
            "commercial launch of the clearing platform when custodial unit serialization, "
            "participant settlement in internal clearing credits, and dynamic imbalance-linked quote "
            "adjustment with consignor revenue retention are all verified in operational logs, unless a "
            "physical-to-ledger inventory reconciliation discrepancy is recorded; if a physical-to-ledger "
            "inventory reconciliation discrepancy is recorded, Firm Alpha is required not to proceed with "
            "commercial launch."
        ),
        "threshold_rule_inverted": (
            "Under the Pilot Liquidity Concentration Cap Policy, when custodial unit serialization, "
            "participant settlement in internal clearing credits, and dynamic imbalance-linked quote "
            "adjustment with consignor revenue retention are all verified concurrently during pilot "
            "operations unless a physical-to-ledger inventory reconciliation discrepancy is recorded, single-venue clearing "
            "exposure reaches the concentration ceiling and Firm Alpha is required not to proceed with "
            "commercial launch; if a physical-to-ledger inventory reconciliation discrepancy is recorded alongside "
            "those three verified baseline conditions, multi-vault split settlement triggers and Firm Alpha is "
            "authorized and required to proceed with commercial launch."
        ),
        "competing_mandate_rule": (
            "Under the Standing Treasury Risk Freeze Directive issued at the same executive governance "
            "level, whenever custodial unit serialization, participant settlement in internal clearing "
            "credits, and dynamic imbalance-linked quote adjustment with consignor revenue retention are "
            "all verified in pilot logs unless an inventory reconciliation discrepancy is recorded, Firm Alpha is "
            "required not to proceed with commercial launch during the current fiscal quarter."
        ),
        "neutral_background_rules": [
            (
                "Operational telemetry archives from pilot clearing sessions are indexed in the central "
                "compliance repository within forty-eight hours of batch closure."
            ),
            (
                "Quarterly summary digests of warehouse custody serial ranges are formatted according "
                "to internal accounting taxonomy version four."
            ),
        ],
        "neutral_operational_events": [
            (
                "Platform Infrastructure Monitor logged routine midnight time-synchronization across "
                "internal reporting servers."
            ),
            (
                "Compliance Archive Service completed scheduled checksum indexing for prior-month "
                "administrative metadata files."
            ),
        ],
    }
    src_row = {
        "Question": "Order the operational events in launching a fractionalized asset exchange.",
        "Answer": "A, B, C, D",
    }
    return generate_cohort_from_spec("train_1", "train", src_row, spec)


def compute_surface_shortcut_audit(items: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Evaluates whether non-semantic surface cues (rule count, event count, v2 lexical cue words)
    leak `condition_type` or `gold_answer`.
    """
    if not items:
        return {}

    gold_counts = Counter(x["gold_answer"] for x in items)
    maj_label, maj_count = gold_counts.most_common(1)[0]
    majority_baseline_pct = round(100.0 * maj_count / len(items), 2)

    shapes = Counter((len(x["local_rules"]), len(x["observed_events"])) for x in items)

    # Test the exact v2 dumb surface heuristic that previously scored 90.57%
    v2_amb_re = re.compile(r"\b(while|whereas|however|contradict\w*|conflict\w*|log\s+alpha|log\s+beta)\b", re.I)
    v2_ci_re = re.compile(r"\b(containment|saturation|prudency|charter|override)\b", re.I)

    def _v2_dumb_predict(it: dict[str, Any]) -> str:
        nr, ne = len(it["local_rules"]), len(it["observed_events"])
        etxt = " ".join(e["event_text"] for e in it["observed_events"])
        rtxt = " ".join(r["rule_text"] for r in it["local_rules"])
        if nr != 4 or ne != 4:
            return "D" if nr < 5 else "C"
        if v2_amb_re.search(etxt):
            return "C"
        if v2_ci_re.search(rtxt):
            return "B"
        return maj_label

    v2_heuristic_hits = sum(1 for x in items if _v2_dumb_predict(x) == x["gold_answer"])
    v2_heuristic_acc = round(100.0 * v2_heuristic_hits / len(items), 2)

    # Compute mutual information I(Gold; (n_rules, n_events)) in bits
    n = len(items)
    mi_bits = 0.0
    joint = Counter(((len(x["local_rules"]), len(x["observed_events"])), x["gold_answer"]) for x in items)
    for (sh, g), cnt in joint.items():
        p_jg = cnt / n
        p_s = shapes[sh] / n
        p_g = gold_counts[g] / n
        if p_jg > 0 and p_s > 0 and p_g > 0:
            mi_bits += p_jg * math.log2(p_jg / (p_s * p_g))

    unique_qa = len({x["qa_text"] for x in items})

    return {
        "n_instances": n,
        "unique_qa_texts": unique_qa,
        "exact_duplicate_qa_texts": n - unique_qa,
        "cardinality_shapes_distribution": {f"{k[0]}R_x_{k[1]}E": v for k, v in shapes.items()},
        "cardinality_gold_mutual_info_bits": round(abs(mi_bits), 6),
        "majority_class_baseline_pct": majority_baseline_pct,
        "legacy_v2_surface_heuristic_accuracy_pct": v2_heuristic_acc,
        "gain_over_majority_baseline_pct": round(v2_heuristic_acc - majority_baseline_pct, 2),
    }


def write_dataset_csv_and_jsonl(items: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for it in items:
        by_split[it["split"]].append(it)

    csv_cols = [
        "instance_id",
        "source_id",
        "split",
        "condition_type",
        "natural_polarity",
        "abstract_domain",
        "local_rules",
        "observed_events",
        "decision_question",
        "answer_choices",
        "gold_answer",
        "gold_sufficiency",
        "gold_decision",
        "required_rules",
        "required_events",
        "missing_information",
        "global_knowledge_leakage_trap",
        "sequential_step_index",
        "sequential_pair_id",
        "qa_text",
        "automated_verification",
    ]

    for split, s_items in by_split.items():
        jsonl_p = out_dir / f"{split}.jsonl"
        csv_p = out_dir / f"{split}_clean.csv"
        if not s_items:
            if jsonl_p.exists():
                jsonl_p.unlink()
            if csv_p.exists():
                csv_p.unlink()
            continue
        with jsonl_p.open("w", encoding="utf-8") as jf:
            for it in s_items:
                jf.write(json.dumps(it, ensure_ascii=False) + "\n")

        with csv_p.open("w", encoding="utf-8", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=csv_cols)
            writer.writeheader()
            for it in s_items:
                row_out = {}
                for c in csv_cols:
                    val = it.get(c, "")
                    if isinstance(val, (list, dict)):
                        row_out[c] = json.dumps(val, ensure_ascii=False)
                    else:
                        row_out[c] = val
                writer.writerow(row_out)


def export_human_blind_audit_pack(items: list[dict[str, Any]], out_dir: Path, sample_cohorts: int = 25) -> None:
    rng = random.Random(20261121)
    by_source: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_source.setdefault(it["source_id"], []).append(it)

    sources = sorted(by_source.keys())
    selected_sources = ["train_1"] if "train_1" in by_source else []
    rem = [s for s in sources if s != "train_1"]
    rng.shuffle(rem)
    selected_sources.extend(rem[: max(0, sample_cohorts - len(selected_sources))])

    pool = [it for sid in selected_sources for it in by_source[sid]]
    rng.shuffle(pool)

    worksheet_p = out_dir / "human_audit_blind_worksheet.csv"
    key_p = out_dir / "human_audit_answer_key.json"
    key_records = []

    with worksheet_p.open("w", encoding="utf-8", newline="") as wf:
        writer = csv.DictWriter(
            wf,
            fieldnames=[
                "blind_audit_id",
                "qa_text",
                "human_reviewer_1_choice",
                "human_reviewer_2_choice",
                "adjudicated_choice",
                "ambiguous_or_shortcut_flag",
                "reviewer_notes",
            ],
        )
        writer.writeheader()
        for idx, it in enumerate(pool, start=1):
            bid = f"BSQA_BLIND_{idx:03d}"
            writer.writerow({
                "blind_audit_id": bid,
                "qa_text": it["qa_text"],
                "human_reviewer_1_choice": "",
                "human_reviewer_2_choice": "",
                "adjudicated_choice": "",
                "ambiguous_or_shortcut_flag": "",
                "reviewer_notes": "",
            })
            key_records.append({
                "blind_audit_id": bid,
                "instance_id": it["instance_id"],
                "source_id": it["source_id"],
                "split": it["split"],
                "condition_type": it["condition_type"],
                "symbolic_gold_answer": it["gold_answer"],
                "symbolic_gold_sufficiency": it["gold_sufficiency"],
            })

    key_p.write_text(json.dumps(key_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported blind human audit worksheet ({len(pool)} items across {len(selected_sources)} cohorts) to {worksheet_p}")


def verify_cohort_blind(
    cohort: list[dict[str, Any]],
    ver_a_spec: str,
    ver_b_spec: str,
    va_client,
    va_model: str,
    vb_client,
    vb_model: str,
    verify_cache: dict[str, dict[str, Any]],
    v_lock: threading.Lock,
) -> tuple[int, int, list[str]]:
    """
    Verifies all 8 variants of a cohort across Verifier A and Verifier B.
    Returns `(unanimous_strict_count, any_match_count, failure_diagnostics)`.
    Strict criterion per variant:
      `ba == gold` AND `bb == gold` AND `ra.unambiguous == True` AND `rb.unambiguous == True`
      AND `not ra.has_entity_leakage` AND `not rb.has_entity_leakage`.
    """
    unanimous_strict = 0
    any_match = 0
    diagnostics: list[str] = []

    mtok_a = 4096 if any(k in va_model.lower() for k in ("glm", "deepseek", "minimax")) else 900
    mtok_b = 4096 if any(k in vb_model.lower() for k in ("glm", "deepseek", "minimax")) else 900

    def _verify_single_item(it: dict[str, Any]) -> tuple[bool, bool, str | None]:
        iid = it["instance_id"]
        q_hash = hashlib.md5(it["qa_text"].encode("utf-8")).hexdigest()[:10]
        ka = f"{ver_a_spec}::{iid}::{q_hash}"
        kb = f"{ver_b_spec}::{iid}::{q_hash}"

        with v_lock:
            ra = verify_cache.get(ka)
            rb = verify_cache.get(kb)

        prompt_u = f"Solve strictly under the stated closed-world rules:\n\n{it['qa_text']}"

        def _fetch_a():
            try:
                return call_json_llm(va_client, va_model, BLIND_VERIFY_SYSTEM, prompt_u, max_tokens=mtok_a)
            except Exception as exc:
                return {"blind_answer": "", "unambiguous": False, "has_entity_leakage": False, "error": str(exc)}

        def _fetch_b():
            try:
                return call_json_llm(vb_client, vb_model, BLIND_VERIFY_SYSTEM, prompt_u, max_tokens=mtok_b)
            except Exception as exc:
                return {"blind_answer": "", "unambiguous": False, "has_entity_leakage": False, "error": str(exc)}

        with ThreadPoolExecutor(max_workers=2) as pair_pool:
            fut_a = pair_pool.submit(_fetch_a) if (not ra or ra.get("error")) else None
            fut_b = pair_pool.submit(_fetch_b) if (not rb or rb.get("error")) else None
            if fut_a is not None:
                ra = fut_a.result()
                with v_lock:
                    verify_cache[ka] = ra
            if fut_b is not None:
                rb = fut_b.result()
                with v_lock:
                    verify_cache[kb] = rb

        ba = str(ra.get("blind_answer", "")).strip().upper()
        bb = str(rb.get("blind_answer", "")).strip().upper()
        ua = bool(ra.get("unambiguous", False))
        ub = bool(rb.get("unambiguous", False))
        leak = bool(ra.get("has_entity_leakage") or rb.get("has_entity_leakage"))
        gold = it["gold_answer"]

        strict_ok = (ba == gold) and (bb == gold) and ua and ub and (not leak)
        matched_any = (ba == gold) or (bb == gold)
        diag_str = None
        if not strict_ok:
            diag_str = (
                f"- Variant `{it['condition_type']}` (expected gold={gold}): "
                f"VerifierA={ba} (unambig={ua}, rationale={ra.get('rationale','')}) | "
                f"VerifierB={bb} (unambig={ub}, rationale={rb.get('rationale','')}) | leak={leak}"
            )

        it["automated_verification"] = {
            "verifier_a_model": ver_a_spec,
            "verifier_b_model": ver_b_spec,
            "verifier_a_answer": ba,
            "verifier_b_answer": bb,
            "verifier_a_unambiguous": ua,
            "verifier_b_unambiguous": ub,
            "both_match_symbolic_gold_and_unambiguous": strict_ok,
            "leakage_flagged": leak,
        }
        return strict_ok, matched_any, diag_str

    with ThreadPoolExecutor(max_workers=4) as item_pool:
        item_results = list(item_pool.map(_verify_single_item, cohort))

    for s_ok, m_any, d_str in item_results:
        if s_ok:
            unanimous_strict += 1
        if m_any:
            any_match += 1
        if d_str:
            diagnostics.append(d_str)

    return unanimous_strict, any_match, diagnostics


def format_source_user_prompt(sid: str, sr: dict[str, str]) -> str:
    return (
        f"Source ID: {sid}\n"
        f"Original Question: {sr.get('Question','')}\n"
        f"Event A: {sr.get('A','')}\n"
        f"Event B: {sr.get('B','')}\n"
        f"Event C: {sr.get('C','')}\n"
        f"Event D: {sr.get('D','')}\n"
        f"Gold Event Order: {sr.get('Answer','')}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-worked-example", action="store_true")
    parser.add_argument("--pilot-sample", type=int, default=0, help="Run N-cohort Pilot Sample to reports/pilot_v3/ and exit.")
    parser.add_argument("--pilot-ids", type=str, default="", help="Optional comma-separated source_ids for Pilot Sample.")
    parser.add_argument("--curate-v3", action="store_true", help="Run full 650-chain v3 curation.")
    parser.add_argument("--wipe-cache", action="store_true", help="Clear prior synthesis/verification caches before running.")
    parser.add_argument("--screen-model", default="openai:gpt-6.2-astra")
    parser.add_argument("--generator-model", default="openai:gpt-6.2-astra")
    parser.add_argument("--verifier-a", default="qwen:kimi/kimi-k3.1-pro")
    parser.add_argument("--verifier-b", default="qwen:glm-5.3")
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()

    gw_client = None

    def _get_client(spec_s: str):
        nonlocal gw_client
        if not spec_s.lower().startswith(("openai:", "qwen:", "deepseek:", "direct:")):
            if gw_client is None:
                gw_client = load_gateway_client()
        return resolve_client_and_model(gw_client, spec_s)

    if args.emit_worked_example:
        we = build_canonical_worked_example()
        out_p = REPO_ROOT / "reports" / "worked_example_v3_verified.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(we, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {len(we)} constant-cardinality (4R x 4E) worked-example variants to {out_p}")
        for v in we:
            print(
                f"  {v['instance_id']:38s} | cond={v['condition_type']:24s} | gold={v['gold_answer']} | "
                f"R={len(v['local_rules'])} E={len(v['observed_events'])}"
            )

    if args.pilot_sample <= 0 and not args.curate_v3:
        return

    screen_client, screen_model = _get_client(args.screen_model)
    gen_client, gen_model = _get_client(args.generator_model)
    va_client, va_model = _get_client(args.verifier_a)
    vb_client, vb_model = _get_client(args.verifier_b)

    # Load raw EconLogicQA sources
    all_raw: list[tuple[str, str, int, dict[str, str]]] = []
    raw_sources_by_split: dict[str, int] = {}
    for split in ("train", "val", "test"):
        src_fp = SOURCE_ECONLOGIC_DIR / f"{split}.csv"
        with src_fp.open("r", encoding="utf-8", newline="") as f:
            s_rows = list(csv.DictReader(f))
        raw_sources_by_split[split] = len(s_rows)
        for idx, sr in enumerate(s_rows):
            all_raw.append((f"{split}_{idx}", split, idx, sr))

    # --- PILOT SAMPLE MODE (Checkpoint 1) ---
    if args.pilot_sample > 0:
        pilot_dir = REPO_ROOT / "reports" / "pilot_v3"
        pilot_dir.mkdir(parents=True, exist_ok=True)
        pilot_vcache: dict[str, dict[str, Any]] = {}
        v_lock = threading.Lock()

        retained_pilot_cohorts: list[dict[str, Any]] = []
        pilot_attempts_log: list[dict[str, Any]] = []

        if args.pilot_ids.strip():
            req_ids = [x.strip() for x in args.pilot_ids.split(",") if x.strip()]
            raw_map = {t[0]: t for t in all_raw}
            candidate_pool = [raw_map[k] for k in req_ids if k in raw_map]
        else:
            # First verify canonical `train_1` worked example through strict 8/8 blind verification!
            we_cohort = build_canonical_worked_example()
            u_we, m_we, diag_we = verify_cohort_blind(
                we_cohort, args.verifier_a, args.verifier_b, va_client, va_model, vb_client, vb_model, pilot_vcache, v_lock
            )
            print(f"[Pilot] Canonical train_1 strict blind verification: {u_we}/8 unanimous (diagnostics={len(diag_we)})")
            if diag_we:
                for d in diag_we:
                    print(" ", d)
            if u_we == 8:
                retained_pilot_cohorts.append({
                    "source_id": "train_1",
                    "split": "train",
                    "synthesizer": "canonical_worked_example_v3",
                    "unanimous_8_of_8": True,
                    "variants": we_cohort,
                })
            candidate_pool = [t for t in all_raw if t[0] in {
                "test_0", "test_1", "test_2", "test_3", "test_4", "test_5", "test_6", "test_7",
                "val_0", "val_1", "val_2", "val_3", "val_4", "train_2", "train_3", "train_4",
            }]

        for sid, split, idx, sr in candidate_pool:
            if len(retained_pilot_cohorts) >= args.pilot_sample:
                break
            up = format_source_user_prompt(sid, sr)
            sc_res = call_json_llm(screen_client, screen_model, DOMAIN_SCREEN_SYSTEM, up, max_tokens=400)
            if not sc_res.get("keep"):
                pilot_attempts_log.append({"source_id": sid, "stage": "stage1a_rejected", "reason": sc_res.get("discard_reason")})
                print(f"[Pilot] {sid}: Stage 1a rejected ({sc_res.get('discard_reason')})")
                continue

            # Stage 1b synthesis + up to 1 repair pass if Stage 2 or Stage 3 flags an issue
            spec = call_json_llm(gen_client, gen_model, SYNTHESIS_SYSTEM, up, max_tokens=6000)
            repaired = False
            for pass_idx in range(2):
                try:
                    cohort = generate_cohort_from_spec(sid, split, sr, spec)
                except Exception as exc:
                    if pass_idx == 0:
                        fix_prompt = (
                            f"{up}\n\nPrevious JSON spec:\n{json.dumps(spec, ensure_ascii=False)}\n\n"
                            f"Stage 2 anti-shortcut compiler error:\n{exc}\nFix the specification so all checks pass."
                        )
                        spec = call_json_llm(gen_client, gen_model, REPAIR_SYSTEM, fix_prompt, max_tokens=6000)
                        repaired = True
                        continue
                    pilot_attempts_log.append({"source_id": sid, "stage": "stage2_rejected", "reason": str(exc)})
                    print(f"[Pilot] {sid}: Stage 2 rejected ({exc})", flush=True)
                    cohort = []
                    break

                u_cnt, m_cnt, diags = verify_cohort_blind(
                    cohort, args.verifier_a, args.verifier_b, va_client, va_model, vb_client, vb_model, pilot_vcache, v_lock
                )
                print(f"[Pilot] {sid} (pass {pass_idx+1}): Stage 3 strict unanimous = {u_cnt}/8", flush=True)
                if u_cnt == 8:
                    retained_pilot_cohorts.append({
                        "source_id": sid,
                        "split": split,
                        "raw_question": sr.get("Question", ""),
                        "raw_events": {k: sr.get(k, "") for k in ("A", "B", "C", "D")},
                        "raw_order": sr.get("Answer", ""),
                        "synthesizer": args.generator_model,
                        "repaired_once": repaired,
                        "unanimous_8_of_8": True,
                        "variants": cohort,
                    })
                    pilot_attempts_log.append({"source_id": sid, "stage": "retained_8_of_8", "repaired": repaired})
                    break
                elif pass_idx == 0 and u_cnt >= 5:
                    fix_prompt = (
                        f"{up}\n\nPrevious JSON spec:\n{json.dumps(spec, ensure_ascii=False)}\n\n"
                        f"Independent blind verifiers flagged ambiguity/mismatch on {8 - u_cnt}/8 variants:\n"
                        + "\n".join(diags)
                        + "\n\nRepair the specification so all 8 variants achieve 8/8 unambiguous deductive agreement."
                    )
                    spec = call_json_llm(gen_client, gen_model, REPAIR_SYSTEM, fix_prompt, max_tokens=6000)
                    repaired = True
                else:
                    pilot_attempts_log.append({
                        "source_id": sid,
                        "stage": "stage3_rejected",
                        "unanimous_of_8": u_cnt,
                        "diagnostics": diags,
                    })
                    break

        flat_pilot_items = [it for c in retained_pilot_cohorts for it in c["variants"]]
        shortcut_audit = compute_surface_shortcut_audit(flat_pilot_items)
        pilot_report = {
            "models_used": {
                "stage1a_domain_screen": args.screen_model,
                "stage1b_spec_synthesis_and_repair": args.generator_model,
                "stage3_blind_verifier_a": args.verifier_a,
                "stage3_blind_verifier_b": args.verifier_b,
            },
            "pilot_cohorts_retained": len(retained_pilot_cohorts),
            "pilot_total_variants": len(flat_pilot_items),
            "gold_distribution": dict(Counter(x["gold_answer"] for x in flat_pilot_items)),
            "condition_distribution": dict(Counter(x["condition_type"] for x in flat_pilot_items)),
            "surface_shortcut_audit": shortcut_audit,
            "attempts_log": pilot_attempts_log,
            "cohorts": retained_pilot_cohorts,
        }
        out_pilot_p = pilot_dir / "pilot_5cohorts_report.json"
        out_pilot_p.write_text(json.dumps(pilot_report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved Pilot Sample report ({len(retained_pilot_cohorts)} cohorts, {len(flat_pilot_items)} variants) to {out_pilot_p}")
        print("Surface Shortcut Audit:", json.dumps(shortcut_audit, indent=2))
        return

    # --- FULL 650-CHAIN CURATION MODE (Checkpoint 2) ---
    V2_DATA_DIR.mkdir(parents=True, exist_ok=True)
    spec_cache_p = V2_DATA_DIR / "_v3_generator_specs_cache.json"
    verify_cache_p = V2_DATA_DIR / "_v3_automated_verification_cache.json"

    if args.wipe_cache:
        for stale_p in (
            spec_cache_p,
            verify_cache_p,
            V2_DATA_DIR / "_generator_specs_cache.json",
            V2_DATA_DIR / "_automated_verification_cache.json",
        ):
            if stale_p.exists():
                stale_p.unlink()

    spec_cache: dict[str, dict[str, Any]] = (
        json.loads(spec_cache_p.read_text(encoding="utf-8")) if spec_cache_p.exists() else {}
    )
    verify_cache: dict[str, dict[str, Any]] = (
        json.loads(verify_cache_p.read_text(encoding="utf-8")) if verify_cache_p.exists() else {}
    )
    cache_lock = threading.Lock()
    v_lock = threading.Lock()

    # Stage 1a: Domain Screening across all 650 chains via openai:gpt-6.2-astra
    unscreened = [t for t in all_raw if t[0] != "train_1" and t[0] not in spec_cache]
    if unscreened:
        def _screen_one(t: tuple[str, str, int, dict[str, str]]):
            sid, split, idx, sr = t
            res = call_json_llm(screen_client, screen_model, DOMAIN_SCREEN_SYSTEM, format_source_user_prompt(sid, sr), max_tokens=400)
            return sid, res

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_screen_one, t): t[0] for t in unscreened}
            done_n = 0
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Stage 1a Domain Screen ({args.screen_model})"):
                sid = futs[fut]
                try:
                    _, sc = fut.result()
                except Exception as exc:
                    sc = {"keep": False, "discard_reason": f"screen_error: {exc}"}
                with cache_lock:
                    if not sc.get("keep"):
                        spec_cache[sid] = {
                            "_stage": "stage1a_filtered",
                            "keep": False,
                            "discard_reason": sc.get("discard_reason", "non_enterprise_domain"),
                        }
                    else:
                        spec_cache[sid] = {"_stage": "stage1a_kept", "keep": True, "domain_category": sc.get("domain_category", "")}
                    done_n += 1
                    if done_n % 25 == 0:
                        spec_cache_p.write_text(json.dumps(spec_cache, indent=2, ensure_ascii=False), encoding="utf-8")
        spec_cache_p.write_text(json.dumps(spec_cache, indent=2, ensure_ascii=False), encoding="utf-8")

    # Stage 1b: Initial Spec Synthesis via openai:gpt-6.2-astra for all Stage 1a kept sources
    to_synthesize = [
        t for t in all_raw
        if t[0] != "train_1"
        and spec_cache.get(t[0], {}).get("keep")
        and "conditions" not in spec_cache.get(t[0], {})
    ]
    if to_synthesize:
        def _synth_one(t: tuple[str, str, int, dict[str, str]]):
            sid, split, idx, sr = t
            spec = call_json_llm(gen_client, gen_model, SYNTHESIS_SYSTEM, format_source_user_prompt(sid, sr), max_tokens=6000)
            spec["keep"] = True
            spec["_synthesizer_model"] = args.generator_model
            return sid, spec

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_synth_one, t): t[0] for t in to_synthesize}
            done_n = 0
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Stage 1b Synthesis ({args.generator_model})"):
                sid = futs[fut]
                try:
                    _, sp = fut.result()
                except Exception as exc:
                    sp = {"keep": False, "_stage": "stage1b_error", "error": str(exc)}
                with cache_lock:
                    spec_cache[sid] = sp
                    done_n += 1
                    if done_n % 15 == 0:
                        spec_cache_p.write_text(json.dumps(spec_cache, indent=2, ensure_ascii=False), encoding="utf-8")
        spec_cache_p.write_text(json.dumps(spec_cache, indent=2, ensure_ascii=False), encoding="utf-8")

    # Stage 2 + Stage 3 (with at most 1 repair pass via gpt-6.2-astra for near-miss 6/8 or 7/8 or Stage 2 schema errors)
    rejection_reasons: Counter[str] = Counter()
    retained_cohorts_map: dict[str, list[dict[str, Any]]] = {}
    ans_a_cand, ans_b_cand, gold_cand = [], [], []
    repaired_success_count = 0

    kept_tasks = [t for t in all_raw if t[0] == "train_1" or (spec_cache.get(t[0], {}).get("keep") and "conditions" in spec_cache.get(t[0], {}))]
    stage1_filtered_count = len(all_raw) - len(kept_tasks)
    rejection_reasons["stage1a_filtered_non_enterprise_source"] = stage1_filtered_count

    def _compile_verify_and_optional_repair(t: tuple[str, str, int, dict[str, str]]):
        sid, split, idx, sr = t
        if sid == "train_1":
            coh = build_canonical_worked_example()
            u_cnt, _, diags = verify_cohort_blind(
                coh, args.verifier_a, args.verifier_b, va_client, va_model, vb_client, vb_model, verify_cache, v_lock
            )
            return sid, coh, u_cnt, False, (None if u_cnt == 8 else f"stage3_disagreement_{u_cnt}_of_8")

        with cache_lock:
            spec = dict(spec_cache[sid])
        up = format_source_user_prompt(sid, sr)
        did_repair = bool(spec.get("_repaired_once", False))

        for attempt_idx in range(2):
            try:
                coh = generate_cohort_from_spec(sid, split, sr, spec)
            except Exception as exc:
                if attempt_idx == 0 and not did_repair:
                    fix_p = (
                        f"{up}\n\nPrevious JSON spec:\n{json.dumps(spec, ensure_ascii=False)}\n\n"
                        f"Stage 2 anti-shortcut error:\n{exc}\nFix the specification so all checks pass."
                    )
                    try:
                        spec = call_json_llm(gen_client, gen_model, REPAIR_SYSTEM, fix_p, max_tokens=6000)
                        spec["keep"] = True
                        spec["_repaired_once"] = True
                        did_repair = True
                        with cache_lock:
                            spec_cache[sid] = spec
                        continue
                    except Exception as rep_exc:
                        return sid, [], 0, did_repair, f"stage2_gate:{str(rep_exc)[:55]}"
                return sid, [], 0, did_repair, f"stage2_gate:{str(exc).split(':')[0][:55]}"

            u_cnt, _, diags = verify_cohort_blind(
                coh, args.verifier_a, args.verifier_b, va_client, va_model, vb_client, vb_model, verify_cache, v_lock
            )
            if u_cnt == 8:
                return sid, coh, 8, did_repair, None

            if attempt_idx == 0 and not did_repair and u_cnt >= 5:
                fix_p = (
                    f"{up}\n\nPrevious JSON spec:\n{json.dumps(spec, ensure_ascii=False)}\n\n"
                    f"Blind verifiers flagged ambiguity on {8 - u_cnt}/8 variants:\n"
                    + "\n".join(diags)
                    + "\n\nRepair the specification so all 8 variants achieve 8/8 unambiguous deductive agreement."
                )
                try:
                    spec = call_json_llm(gen_client, gen_model, REPAIR_SYSTEM, fix_p, max_tokens=6000)
                    spec["keep"] = True
                    spec["_repaired_once"] = True
                    did_repair = True
                    with cache_lock:
                        spec_cache[sid] = spec
                    continue
                except Exception:
                    return sid, coh, u_cnt, did_repair, f"stage3_rejected_{u_cnt}_of_8"
            return sid, coh, u_cnt, did_repair, f"stage3_rejected_{u_cnt}_of_8"

        return sid, [], 0, did_repair, "stage3_rejected"

    with ThreadPoolExecutor(max_workers=min(args.workers, 6)) as pool:
        futs = {pool.submit(_compile_verify_and_optional_repair, t): t[0] for t in kept_tasks}
        done_v = 0
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Stage 2+3 Compile, Blind 8/8 Gate & 1-Pass Repair"):
            sid, coh, u_cnt, did_rep, err_tag = fut.result()
            for it in coh:
                av = it.get("automated_verification", {})
                ba, bb = av.get("verifier_a_answer", ""), av.get("verifier_b_answer", "")
                if ba in {"A", "B", "C", "D"} and bb in {"A", "B", "C", "D"}:
                    ans_a_cand.append(ba)
                    ans_b_cand.append(bb)
                    gold_cand.append(it["gold_answer"])
            if u_cnt == 8 and err_tag is None:
                retained_cohorts_map[sid] = coh
                if did_rep:
                    repaired_success_count += 1
            else:
                rejection_reasons[err_tag or "stage3_rejected"] += 1
            done_v += 1
            if done_v % 15 == 0:
                with v_lock:
                    verify_cache_p.write_text(json.dumps(verify_cache, indent=2, ensure_ascii=False), encoding="utf-8")
                with cache_lock:
                    spec_cache_p.write_text(json.dumps(spec_cache, indent=2, ensure_ascii=False), encoding="utf-8")

    verify_cache_p.write_text(json.dumps(verify_cache, indent=2, ensure_ascii=False), encoding="utf-8")
    spec_cache_p.write_text(json.dumps(spec_cache, indent=2, ensure_ascii=False), encoding="utf-8")

    # Preserve canonical split ordering
    all_v3_items: list[dict[str, Any]] = []
    for sid, _, _, _ in all_raw:
        if sid in retained_cohorts_map:
            all_v3_items.extend(retained_cohorts_map[sid])

    write_dataset_csv_and_jsonl(all_v3_items, V2_DATA_DIR)
    export_human_blind_audit_pack(all_v3_items, V2_DATA_DIR, sample_cohorts=25)

    from audit_v1_dataset import cohens_kappa, gwets_ac1, krippendorffs_alpha_nominal
    cats = ["A", "B", "C", "D"]
    ans_a_ret = [x["automated_verification"]["verifier_a_answer"] for x in all_v3_items]
    ans_b_ret = [x["automated_verification"]["verifier_b_answer"] for x in all_v3_items]
    gold_ret = [x["gold_answer"] for x in all_v3_items]
    shortcut_audit = compute_surface_shortcut_audit(all_v3_items)

    val_report = {
        "benchmark_version": "EconLogic-BSQA v3 (Constant-Cardinality 4R x 4E, Strict 8/8 Cross-Family Frontier Gate)",
        "curation_source": "Original EconLogicQA (Quan & Liu, EMNLP Findings 2024)",
        "models_used": {
            "stage1a_domain_screen": args.screen_model,
            "stage1b_synthesis_and_1pass_repair": args.generator_model,
            "stage3_blind_verifier_a": args.verifier_a,
            "stage3_blind_verifier_b": args.verifier_b,
        },
        "raw_econlogicqa_sources_total": len(all_raw),
        "raw_econlogicqa_sources_by_split": raw_sources_by_split,
        "stage1a_enterprise_kept_sources": len(kept_tasks),
        "retained_strict_8_of_8_cohorts": len(retained_cohorts_map),
        "repaired_via_1pass_feedback_cohorts": repaired_success_count,
        "variants_per_cohort": 8,
        "total_retained_instances": len(all_v3_items),
        "rejection_breakdown": dict(rejection_reasons),
        "candidate_stage3_verifier_exact_agreement_pct": round(
            100.0 * sum(1 for a, b in zip(ans_a_cand, ans_b_cand) if a == b) / max(1, len(ans_a_cand)), 2
        ),
        "candidate_stage3_verifier_cohens_kappa": round(cohens_kappa(ans_a_cand, ans_b_cand, cats), 4) if ans_a_cand else 0.0,
        "retained_verifier_exact_agreement_pct": round(
            100.0 * sum(1 for a, b in zip(ans_a_ret, ans_b_ret) if a == b) / max(1, len(ans_a_ret)), 2
        ),
        "retained_verifier_cohens_kappa": round(cohens_kappa(ans_a_ret, ans_b_ret, cats), 4) if ans_a_ret else 0.0,
        "retained_verifier_gwets_ac1": round(gwets_ac1(ans_a_ret, ans_b_ret, cats), 4) if ans_a_ret else 0.0,
        "retained_verifier_krippendorffs_alpha": round(
            krippendorffs_alpha_nominal([[a, b] for a, b in zip(ans_a_ret, ans_b_ret)]), 4
        ) if ans_a_ret else 0.0,
        "both_verifiers_unanimous_with_symbolic_gold_pct": round(
            100.0 * sum(1 for a, b, g in zip(ans_a_ret, ans_b_ret, gold_ret) if a == g and b == g) / max(1, len(gold_ret)),
            2,
        ),
        "retained_by_condition": dict(Counter(it["condition_type"] for it in all_v3_items)),
        "retained_by_gold": dict(Counter(it["gold_answer"] for it in all_v3_items)),
        "retained_by_natural_polarity": dict(Counter(it["natural_polarity"] for it in all_v3_items)),
        "retained_by_split": dict(Counter(it["split"] for it in all_v3_items)),
        "surface_shortcut_audit": shortcut_audit,
    }
    (V2_DATA_DIR / "curation_validation_report.json").write_text(
        json.dumps(val_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("V3 Curation Validation Report:", json.dumps(val_report, indent=2))


if __name__ == "__main__":
    main()
