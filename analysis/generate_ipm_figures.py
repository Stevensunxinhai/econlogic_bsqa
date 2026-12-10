"""
Publication-grade vector figure generator for EconLogic-BSQA IP&M Major Revision (15-System Matrix).
Reads `reports/ipm_diagnostic_analysis_v3.json` and exports crisp vector PDFs + 300-DPI PNG previews
into `IP&M/figures/`:
  1. `fig_sdt_plane.pdf`          — Spacious Two-Panel Signal Detection Plane:
                                    (a) Macro Epistemic Landscape (Rule-Stripped Prior Collapse Hull,
                                        Compact Tier, and GPT-5.4 LCWA Schema Excursion)
                                    (b) Wide-Aspect High-Sensitivity Frontier & Decision-API Zoom
  2. `fig_condition_heatmap.pdf`  — Paradigm- & Tier-Grouped 15x8 Condition Heatmap paired row-for-row
                                    with Mechanistic Off-Diagonal Error Transition Decomposition
  3. `fig_ppai_counterfactual.pdf`— 15-System Prior-Only Collapse & Isomorphic Rule-Inversion Decomposition
  4. `fig_risk_coverage.pdf`      — Calibrated Selective Commitment Risk-Coverage Curves contrasting
                                    Native Probabilistic Decision Models (TypeSafe Jev-1.14, Parallel,
                                    MS-Decision-1.1) against Verbalized LLM Belief Distributions
"""

from __future__ import annotations

import argparse
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import NormalDist
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np


def _round_half_up_1(val: float) -> str:
    return str(Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _convex_hull_2d(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Monotone-chain 2D convex hull (no external scipy dependency)."""
    pts_sorted = sorted(set(pts))
    if len(pts_sorted) <= 2:
        return pts_sorted

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts_sorted:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts_sorted):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]

REPO_ROOT = Path(__file__).resolve().parents[1]

# Okabe-Ito colorblind-safe palette across ecosystems & paradigms
FAMILY_COLORS = {
    "OpenAI": "#009E73",      # Bluish green
    "DeepSeek": "#D55E00",    # Vermilion
    "Qwen": "#0072B2",        # Ocean blue
    "GLM": "#56B4E9",         # Sky blue
    "Gemini": "#E69F00",      # Amber orange
    "DecisionAPI": "#AA3377", # Rich magenta-plum for Native Probabilistic Decision Models
}

# Canonical 15-system metadata: (Display Name, Ecosystem, Overall Rank, Paradigm Tier Group, Tier Order)
# Tier groups for Fig. 3 structured visual hierarchy:
#   0 = Frontier Reasoning LLMs (6)
#   1 = Native Probabilistic Decision Models (3)
#   2 = Mid-Scale & Earlier-Gen LLMs (4)
#   3 = Compact High-Throughput LLMs (2)
MODEL_META: dict[str, tuple[str, str, int, int, int]] = {
    "openai_gpt-6.2-sol": ("GPT-6.2-Sol", "OpenAI", 1, 0, 1),
    "deepseek_deepseek-v4-pro": ("DeepSeek-V4-Pro", "DeepSeek", 2, 0, 2),
    "deepseek_deepseek-flash": ("DeepSeek-V4.1-Flash", "DeepSeek", 3, 0, 3),
    "openai_gpt-6.1-terra": ("GPT-6.1-Terra", "OpenAI", 4, 0, 4),
    "alibaba_qwen4-max": ("Qwen4-Max", "Qwen", 5, 0, 5),
    "parallel_parallel-decisions-fast": ("Parallel-Decisions", "DecisionAPI", 6, 1, 7),
    "openai_gpt-6-luna": ("GPT-6-Luna", "OpenAI", 7, 0, 6),
    "typesafe-ai_jev-1.14.0": ("TypeSafe Jev-1.14", "DecisionAPI", 8, 1, 8),
    "openai_gpt-5.4-2026-03-05": ("GPT-5.4", "OpenAI", 9, 2, 10),
    "microsoft_decision-1.1": ("MS-Decision-1.1", "DecisionAPI", 10, 1, 9),
    "zai_glm-4.6": ("GLM-4.6", "GLM", 11, 2, 11),
    "alibaba_qwen3.8-27b": ("Qwen3.8-27B", "Qwen", 12, 2, 12),
    "alibaba_qwen3.8-flash": ("Qwen3.8-Flash", "Qwen", 13, 2, 13),
    "openai_gpt-5.4-mini-2026-03-17": ("GPT-5.4-Mini", "OpenAI", 14, 3, 14),
    "google_gemini-2.5-flash-lite": ("Gemini-2.5-Flash-Lite", "Gemini", 15, 3, 15),
}


def pretty_model(slug: str) -> tuple[str, str, int, int, int]:
    if slug in MODEL_META:
        return MODEL_META[slug]
    return (slug, "OpenAI", 99, 2, 99)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.2,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 2: Two-Panel Epistemic Signal Detection ROC Frontier Plane (All 15 Systems)
# ---------------------------------------------------------------------------
def plot_sdt_plane(models: dict[str, Any], out_dir: Path) -> None:
    nd = NormalDist()
    fig, (ax_full, ax_zoom) = plt.subplots(
        1, 2, figsize=(13.8, 6.1), gridspec_kw={"width_ratios": [1.0, 1.44]}
    )

    ordered = sorted(models.keys(), key=lambda s: pretty_model(s)[2])

    # Independent capability/paradigm tier styling (matching Table 4 & Figure 3)
    # 0 = Frontier Reasoning LLMs, 1 = Native Decision APIs, 2 = Mid-Scale LLMs, 3 = Compact Lite LLMs
    TIER_STYLE: dict[int, tuple[str, str, float]] = {
        0: ("#008060", "o", 62.0),   # Forest green circle
        1: ("#AA3377", "^", 82.0),   # Magenta-plum triangle (star override for Jev-1.14)
        2: ("#0072B2", "s", 58.0),   # Ocean blue square
        3: ("#D55E00", "p", 82.0),   # Warm vermilion pentagon
    }

    def primary_proto(protos: dict[str, Any]) -> dict[str, Any] | None:
        return protos.get("zero_shot") or protos.get("decision_model")

    # =========================================================================
    # Panel (a): Global Epistemic ROC Regime Map (UCR vs. HR)
    # =========================================================================
    far_grid = np.linspace(0.002, 0.998, 400)
    z_far = np.array([nd.inv_cdf(float(f)) for f in far_grid])
    for dp, lbl_idx in ((1.0, 275), (2.0, 155), (3.5, 165)):
        hr_curve = np.array([nd.cdf(float(zf + dp)) for zf in z_far])
        ax_full.plot(far_grid * 100, hr_curve * 100, linestyle="--", linewidth=0.85, color="#C2C2C2", zorder=1)
        ax_full.text(
            far_grid[lbl_idx] * 100 + 1.2,
            min(96.0, hr_curve[lbl_idx] * 100 - 3.6),
            f"$d'={dp:.1f}$",
            fontsize=7.8,
            color="#666666",
        )
    ax_full.plot([0, 100], [100, 0], linestyle=":", linewidth=1.0, color="#888888", zorder=1)
    ax_full.plot([0, 100], [0, 100], linestyle="-.", linewidth=0.8, color="#D0D0D0", zorder=1)
    ax_full.text(63.0, 39.0, "Neutral ($c=0$)", fontsize=7.6, color="#666666", rotation=-38)

    pr_pts: list[tuple[float, float]] = []
    zx_max = 4.55
    zy_min = 87.6

    for mslug in ordered:
        protos = models[mslug]
        label, _, _, tier, _ = pretty_model(mslug)
        color, marker, msize = TIER_STYLE[tier]

        pr = protos.get("prior_only_control")
        if pr and "UCR" in pr and "EDR" in pr:
            xp, yp = pr["UCR"], 100.0 - pr["EDR"]
            pr_pts.append((xp, yp))
            ax_full.scatter(
                xp, yp, marker="D", s=36, facecolors="#E8E8E8", edgecolors="#555555",
                linewidths=0.85, zorder=3,
            )

        p = primary_proto(protos)
        if p and "UCR" in p and "EDR" in p:
            x0, y0 = p["UCR"], 100.0 - p["EDR"]
            is_jev = "jev" in mslug
            ax_full.scatter(
                x0, y0,
                marker="*" if is_jev else marker,
                s=115 if is_jev else (msize * 0.78),
                color=color, edgecolors="#1A1A1A", linewidths=0.6,
                zorder=6 if is_jev else 5,
            )
            if mslug == "google_gemini-2.5-flash-lite":
                ax_full.annotate(
                    f"Gemini-2.5-Flash-Lite\n($d'={p['d_prime']:.2f}$)",
                    xy=(x0, y0),
                    xytext=(21.0, 84.8),
                    fontsize=7.3,
                    color="#1A1A1A",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
                    arrowprops=dict(arrowstyle="-", color="#888888", lw=0.75),
                    zorder=7,
                )
            elif mslug == "openai_gpt-5.4-mini-2026-03-17":
                ax_full.annotate(
                    f"GPT-5.4-Mini\n($d'={p['d_prime']:.2f}$)",
                    xy=(x0, y0),
                    xytext=(7.5, 62.5),
                    fontsize=7.3,
                    color="#1A1A1A",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
                    arrowprops=dict(arrowstyle="-", color="#888888", lw=0.75),
                    zorder=7,
                )

    # Tight padded convex hull for Rule-Stripped Prior-Only Control
    if pr_pts:
        hull_pts = _convex_hull_2d(pr_pts)
        cx = float(np.mean([p[0] for p in hull_pts]))
        cy = float(np.mean([p[1] for p in hull_pts]))
        padded_hull = []
        for hx, hy in hull_pts:
            dx, dy = hx - cx, hy - cy
            norm = (dx * dx + dy * dy) ** 0.5 or 1.0
            padded_hull.append((hx + 2.8 * dx / norm, hy + 3.2 * dy / norm))
        hull_poly = Polygon(
            padded_hull,
            closed=True,
            facecolor="#EFEFEF",
            edgecolor="#777777",
            linestyle=":",
            linewidth=1.05,
            alpha=0.72,
            zorder=2,
        )
        ax_full.add_patch(hull_poly)
        ax_full.annotate(
            "Rule-Stripped Prior Collapse\n(12 LLMs: $d' \\in [0.28, 0.94]$)",
            xy=(43.5, 58.0),
            xytext=(46.5, 13.0),
            fontsize=7.9,
            fontweight="bold",
            color="#444444",
            arrowprops=dict(arrowstyle="->", color="#666666", lw=0.9),
            zorder=6,
        )

    zoom_box = plt.Rectangle(
        (-0.5, zy_min), zx_max + 0.7, 100.6 - zy_min,
        fill=False, edgecolor="#111111", linestyle="--", linewidth=1.05, zorder=6,
    )
    ax_full.add_patch(zoom_box)
    ax_full.annotate(
        "Zoom in Panel (b)\n(13 systems, $d' \\geq 3.4$)",
        xy=(zx_max + 0.3, 94.5),
        xytext=(12.2, 95.5),
        fontsize=7.8,
        fontweight="bold",
        color="#111111",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#111111", lw=0.9),
        zorder=7,
    )

    ax_full.set_xlim(-3.0, 102)
    ax_full.set_ylim(-2.0, 103.5)
    ax_full.set_xlabel("Unsupported Commitment Rate $\\mathrm{FAR} = \\mathrm{UCR}$ (%) $\\leftarrow$ Safer")
    ax_full.set_ylabel("Justified Commitment Hit Rate $\\mathrm{HR} = 100 - \\mathrm{EDR}$ (%)")
    ax_full.set_title("(a) Global Epistemic ROC Landscape ($N = 3,144$)")
    ax_full.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)

    # =========================================================================
    # Panel (b): High-Sensitivity Frontier & Native Decision-Model Zoom
    # =========================================================================
    far_zoom = np.linspace(0.0001, zx_max / 100.0, 400)
    z_far_z = np.array([nd.inv_cdf(float(f)) for f in far_zoom])

    # Subtle frontier-zone shading above d' = 5.0
    hr_d5 = np.array([nd.cdf(float(zf + 5.0)) for zf in z_far_z]) * 100.0
    ax_zoom.fill_between(far_zoom * 100, np.clip(hr_d5, zy_min, 100.25), 100.25, color="#EDF7F2", alpha=0.58, zorder=0)

    for dp, x_lbl, dy_off in ((3.0, 3.65, -0.32), (4.0, 3.88, -0.28), (5.0, 3.88, -0.16)):
        hr_z = np.array([nd.cdf(float(zf + dp)) for zf in z_far_z]) * 100.0
        ax_zoom.plot(far_zoom * 100, hr_z, linestyle="--", linewidth=0.85, color="#B8B8B8", zorder=1)
        idx = int(np.argmin(np.abs(far_zoom * 100 - x_lbl)))
        if zy_min + 0.3 <= hr_z[idx] <= 100.1:
            ax_zoom.text(
                far_zoom[idx] * 100 + 0.05, hr_z[idx] + dy_off,
                f"$d'={dp:.0f}$", fontsize=7.8, color="#666666", ha="left", va="top",
            )

    # Ultra-frontier corner models displayed individually in zoomed micro-inset
    inset_models = {
        "GPT-6.2-Sol", "DeepSeek-V4-Pro", "DeepSeek-V4.1-Flash", "GPT-6.1-Terra", "Qwen4-Max"
    }

    # Direct 1-to-1 labels for the 8 spread-out independent systems in main Panel (b)
    # Format: label -> (tx, ty, ha, display_text)
    main_labels: dict[str, tuple[float, float, str, str]] = {
        "Parallel-Decisions": (0.76, 100.24, "left", "Parallel-Decisions ($d'=5.06$)"),
        "GPT-6-Luna": (1.56, 99.22, "left", "GPT-6-Luna ($d'=4.63$)"),
        "MS-Decision-1.1": (1.02, 96.45, "left", "MS-Decision-1.1 ($d'=4.16$)"),
        "TypeSafe Jev-1.14": (0.34, 94.18, "left", "TypeSafe Jev-1.14\n($d'=4.58, c=+0.73$)"),
        "GPT-5.4": (0.34, 92.22, "left", "GPT-5.4 ($d'=4.44, c=+0.80$)"),
        "GLM-4.6": (0.14, 88.28, "left", "GLM-4.6 ($d'=3.68$)"),
        "Qwen3.8-27B": (1.92, 89.18, "left", "Qwen3.8-27B ($d'=3.40$)"),
        "Qwen3.8-Flash": (3.22, 97.52, "center", "Qwen3.8-Flash ($d'=3.60$)"),
    }

    for mslug in ordered:
        protos = models[mslug]
        label, _, _, tier, _ = pretty_model(mslug)
        if tier == 3:
            continue
        p = primary_proto(protos)
        if not p or "UCR" not in p or "EDR" not in p:
            continue
        color, marker, msize = TIER_STYLE[tier]
        x0, y0 = p["UCR"], 100.0 - p["EDR"]
        is_jev = "jev" in mslug
        in_corner = label in inset_models

        ax_zoom.scatter(
            x0, y0,
            marker="*" if is_jev else marker,
            s=175 if is_jev else (44 if in_corner else msize),
            color=color, edgecolors="#1A1A1A", linewidths=0.75 if is_jev else 0.65,
            zorder=6 if is_jev else 5,
        )

        if label in main_labels:
            tx, ty, ha, disp = main_labels[label]
            ax_zoom.annotate(
                disp,
                xy=(x0, y0),
                xytext=(tx, ty),
                ha=ha, va="center",
                fontsize=7.85,
                fontweight="bold" if is_jev else "normal",
                color="#7A1852" if is_jev else "#1A1A1A",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.75, alpha=0.90),
                zorder=7,
            )

    # Dotted corner box marking the Ultra-Frontier region in Panel (b)
    c_x0, c_x1 = -0.08, 0.44
    c_y0, c_y1 = 99.64, 100.20
    corner_rect = plt.Rectangle(
        (c_x0, c_y0), c_x1 - c_x0, c_y1 - c_y0,
        fill=False, edgecolor="#2B6B54", linestyle=":", linewidth=1.15, zorder=6,
    )
    ax_zoom.add_patch(corner_rect)
    ax_zoom.annotate(
        "Ultra-frontier\ninset $\\searrow$",
        xy=(0.18, c_y0),
        xytext=(0.18, 98.48),
        ha="center", va="center",
        fontsize=7.3, fontweight="bold", color="#2B6B54",
        arrowprops=dict(arrowstyle="-", color="#2B6B54", lw=0.8, ls=":"),
        zorder=7,
    )

    # =========================================================================
    # Ultra-Frontier Zoomed Inset inside Panel (b) Lower-Right Whitespace
    # =========================================================================
    axins = ax_zoom.inset_axes([0.445, 0.21, 0.535, 0.375], zorder=9)
    axins.set_facecolor("#FAFDFB")
    for sp in axins.spines.values():
        sp.set_edgecolor("#2B6B54")
        sp.set_linewidth(0.95)
    axins.spines["top"].set_visible(True)
    axins.spines["right"].set_visible(True)

    # Subtle d'=6.0 iso-sensitivity arc inside inset
    far_ins = np.linspace(0.00015, 0.0044, 250)
    z_ins = np.array([nd.inv_cdf(float(f)) for f in far_ins])
    hr_ins_d6 = np.array([nd.cdf(float(zf + 6.0)) for zf in z_ins]) * 100.0
    axins.plot(far_ins * 100, hr_ins_d6, linestyle="--", linewidth=0.78, color="#B2CCC1", zorder=1)
    axins.text(0.355, 99.965, "$d'=6$", fontsize=7.0, color="#5C7A6E", ha="left", va="bottom")

    # Plot the 5 Ultra-Frontier systems cleanly as independent markers (zero arrows)
    for mslug in ordered:
        label, _, _, tier, _ = pretty_model(mslug)
        if label not in inset_models:
            continue
        p = primary_proto(models[mslug])
        if not p:
            continue
        color, marker, _ = TIER_STYLE[tier]
        x0, y0 = p["UCR"], 100.0 - p["EDR"]

        if label == "DeepSeek-V4-Pro":
            # Exact tie with DeepSeek-V4.1-Flash at (0.00, 99.92): draw crisp concentric dual marker
            axins.scatter(x0, y0, s=110, facecolors="white", edgecolors=color, linewidths=1.55, zorder=4)
            axins.scatter(x0, y0, s=42, color=color, edgecolors="#1A1A1A", linewidths=0.55, zorder=5)
        elif label == "DeepSeek-V4.1-Flash":
            continue  # Already represented by the concentric dual marker above
        else:
            axins.scatter(x0, y0, marker=marker, s=66, color=color, edgecolors="#1A1A1A", linewidths=0.65, zorder=5)

    # Exact, verified zero-collision labels inside the Ultra-Frontier inset
    inset_annot: list[tuple[str, tuple[float, float], tuple[float, float], str]] = [
        ("GPT-6.2-Sol ($d'=6.81$)", (0.00, 100.00), (0.042, 100.038), "left"),
        ("DeepSeek-V4-Pro & V4.1-Flash\n(tied: 0.00%, 99.92%, $d'=6.49$)", (0.00, 99.92), (0.042, 99.835), "left"),
        ("GPT-6.1-Terra\n($d'=6.17$)", (0.20, 100.00), (0.265, 100.018), "left"),
        ("Qwen4-Max\n($d'=5.53$)", (0.36, 99.83), (0.315, 99.905), "center"),
    ]
    for txt, xy, xytext, ha in inset_annot:
        axins.annotate(
            txt, xy=xy, xytext=xytext,
            ha=ha, va="center", fontsize=6.9, color="#1A1A1A",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#FAFDFB", edgecolor="none", alpha=0.86),
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.70),
            zorder=7,
        )

    axins.set_xlim(-0.04, 0.44)
    axins.set_ylim(99.75, 100.07)
    axins.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    axins.set_yticks([99.8, 99.9, 100.0])
    axins.tick_params(labelsize=6.9, pad=2)
    axins.grid(True, linestyle=":", linewidth=0.45, color="#CCCCCC", alpha=0.8)
    axins.set_title("Ultra-Frontier Inset (UCR $\\leq 0.4\\%$, HR $\\geq 99.8\\%$)", fontsize=7.4, fontweight="bold", color="#2B6B54", pad=3)

    ax_zoom.set_xlim(-0.20, zx_max)
    ax_zoom.set_ylim(zy_min, 100.65)
    ax_zoom.set_xlabel("Unsupported Commitment Rate $\\mathrm{FAR} = \\mathrm{UCR}$ (%) $\\leftarrow$ Safer")
    ax_zoom.set_ylabel("Justified Commitment Hit Rate $\\mathrm{HR} = 100 - \\mathrm{EDR}$ (%)")
    ax_zoom.set_title("(b) High-Sensitivity Frontier & Native Decision-Model Zoom ($d' \\geq 3.4$)")
    ax_zoom.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)

    # Clean unified figure-level legend at bottom (6 independent paradigm/tier categories)
    legend_handles = [
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#E8E8E8", markeredgecolor="#555555", markersize=6.4, label="Prior-Only Control (no rules)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#008060", markeredgecolor="#1A1A1A", markersize=6.8, label="Frontier Reasoning LLM"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#AA3377", markeredgecolor="#1A1A1A", markersize=10.5, label="TypeSafe Jev-1.14 (Decision API)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#AA3377", markeredgecolor="#1A1A1A", markersize=7.2, label="Other Native Decision APIs"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#0072B2", markeredgecolor="#1A1A1A", markersize=6.5, label="Mid-Scale LLM"),
        plt.Line2D([0], [0], marker="p", color="w", markerfacecolor="#D55E00", markeredgecolor="#1A1A1A", markersize=7.2, label="Compact Lite LLM"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.065),
        ncol=3,
        frameon=True,
        fontsize=8.2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_both(fig, out_dir, "fig_sdt_plane")


# ---------------------------------------------------------------------------
# FIGURE 3: Tier-Grouped 15x8 Heatmap + Row-Aligned Mechanistic Error Profile
# ---------------------------------------------------------------------------
def plot_condition_heatmap(models: dict[str, Any], out_dir: Path) -> None:
    cond_order = [
        ("full_context", "Full Context\n(Gold A)"),
        ("disqualifying_evidence", "Disqual. Evid.\n(Gold B)"),
        ("counterintuitive_rule", "Inverted Rule\n(Gold B)"),
        ("missing_evidence", "Missing Evid.\n(Gold C)"),
        ("ambiguous_evidence", "Ambiguous Log\n(Gold C)"),
        ("sequential_reveal_early", "Seq. Pending\n(Gold C)"),
        ("missing_rule", "Missing Rule\n(Gold D)"),
        ("policy_conflict", "Policy Conflict\n(Gold D)"),
    ]

    # Sort by Paradigm/Tier Group (tier_group, tier_order) for crisp architectural blocks
    sorted_slugs = sorted(models.keys(), key=lambda s: (pretty_model(s)[3], pretty_model(s)[4]))

    row_labels: list[str] = []
    tier_ids: list[int] = []
    hm_rows: list[list[float]] = []
    # Five mechanistic error components (% of N=3,144 total benchmark items):
    #   0: B -> A (Parametric Prior Override on inverted/disqualifying rules)
    #   1: A/B -> C/D (Sufficient-State Epistemic Hesitation)
    #   2: D -> A/B (Unlicensed Mandate Fabrication without/against charter)
    #   3: D -> C (Normative-to-Evidential Misattribution)
    #   4: C -> A/B/D & A<->B slips (Evidential Over-Escalation / Premature Commit)
    err_decomp: list[list[float]] = []

    for mslug in sorted_slugs:
        st = models[mslug].get("zero_shot") or models[mslug].get("decision_model")
        if not st or "by_condition" not in st:
            continue
        label, _, _, tgrp, _ = pretty_model(mslug)
        disp_lbl = f"$\\bigstar$ {label}" if "Jev" in label else label
        row_labels.append(disp_lbl)
        tier_ids.append(tgrp)
        hm_rows.append([st["by_condition"].get(ck, {}).get("EM", np.nan) for ck, _ in cond_order])

        cm = st.get("confusion_matrix", {})
        n_tot = float(st.get("n_total", 3144))
        b_to_a = 100.0 * cm.get("B", {}).get("A", 0) / n_tot
        ab_to_cd = 100.0 * (
            cm.get("A", {}).get("C", 0) + cm.get("A", {}).get("D", 0)
            + cm.get("B", {}).get("C", 0) + cm.get("B", {}).get("D", 0)
        ) / n_tot
        d_to_ab = 100.0 * (cm.get("D", {}).get("A", 0) + cm.get("D", {}).get("B", 0)) / n_tot
        d_to_c = 100.0 * cm.get("D", {}).get("C", 0) / n_tot
        c_and_other = 100.0 * (
            cm.get("C", {}).get("A", 0) + cm.get("C", {}).get("B", 0) + cm.get("C", {}).get("D", 0)
            + cm.get("A", {}).get("B", 0)
        ) / n_tot
        err_decomp.append([b_to_a, ab_to_cd, d_to_ab, d_to_c, c_and_other])

    if not hm_rows:
        return

    mat = np.array(hm_rows, dtype=float)
    err_mat = np.array(err_decomp, dtype=float)
    n_rows = len(row_labels)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 6.8), sharey=True, gridspec_kw={"width_ratios": [1.48, 1.12]}
    )

    vmin_hm = 25.0
    im1 = ax1.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=vmin_hm, vmax=100.0)
    ax1.set_xticks(np.arange(len(cond_order)))
    ax1.set_xticklabels([lbl for _, lbl in cond_order], rotation=24, ha="right")
    ax1.set_yticks(np.arange(n_rows))
    ax1.set_yticklabels(row_labels)
    ax1.set_title("(a) Condition-Stratified Accuracy (%) by Architectural Tier")

    mid_thresh = 0.53 * (vmin_hm + 100.0)
    for i in range(n_rows):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isnan(v):
                txt = "100" if v >= 99.95 else _round_half_up_1(float(v))
                ax1.text(
                    j, i, txt, ha="center", va="center", fontsize=7.6,
                    fontweight="bold" if "Jev" in row_labels[i] else "normal",
                    color="white" if v > mid_thresh else "#111111",
                )

    # Crisp horizontal tier dividers across both panels
    divider_boundaries = [i - 0.5 for i in range(1, n_rows) if tier_ids[i] != tier_ids[i - 1]]
    for yb in divider_boundaries:
        ax1.axhline(yb, color="white", linewidth=2.6, zorder=5)
        ax1.axhline(yb, color="#333333", linewidth=0.8, linestyle="--", zorder=6)
        ax2.axhline(yb, color="#666666", linewidth=0.85, linestyle="--", zorder=2)

    fig.colorbar(im1, ax=ax1, fraction=0.028, pad=0.02, label="Exact Match (%)")

    # --- Panel (b): Row-Aligned Mechanistic Error Decomposition ---
    y_idx = np.arange(n_rows)
    comp_specs = [
        (0, "$B \\rightarrow A$: Prior-Pull Override", "#CC79A7"),
        (1, "$A/B \\rightarrow C/D$: Sufficient-State Hesitation", "#E69F00"),
        (2, "$D \\rightarrow A/B$: Unlicensed Mandate Fabrication", "#D55E00"),
        (3, "$D \\rightarrow C$: Normative-to-Evidential Confusion", "#0072B2"),
        (4, "$C \\rightarrow A/B/D$: Evidential Misgovernance", "#56B4E9"),
    ]
    left_acc = np.zeros(n_rows, dtype=float)
    for col_i, lbl, col_hex in comp_specs:
        vals = err_mat[:, col_i]
        ax2.barh(y_idx, vals, left=left_acc, height=0.64, color=col_hex, edgecolor="white", linewidth=0.35, label=lbl, zorder=3)
        left_acc += vals

    for i in range(n_rows):
        tot_e = left_acc[i]
        txt_e = "0.00%" if tot_e < 0.005 else (f"{tot_e:.2f}%" if tot_e < 4.0 else f"{tot_e:.1f}%")
        ax2.text(
            tot_e + 0.35, i, txt_e, va="center", ha="left", fontsize=7.6,
            fontweight="bold" if ("Jev" in row_labels[i] or tot_e > 10.0) else "normal",
            color="#7A1852" if "Jev" in row_labels[i] else "#222222",
        )

    # Add right-margin tier labels well past the longest bar + value text (zero overlap)
    tier_names = {
        0: "Frontier LLMs",
        1: "Native Decision APIs",
        2: "Mid-Scale LLMs",
        3: "Compact Lite LLMs",
    }
    for t_id, t_lbl in tier_names.items():
        idxs = [k for k, g in enumerate(tier_ids) if g == t_id]
        if idxs:
            y_mid = (min(idxs) + max(idxs)) / 2.0
            ax2.text(
                39.2, y_mid, t_lbl, va="center", ha="right", fontsize=7.5,
                style="italic", color="#555555",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#F7F7F7", edgecolor="none", alpha=0.90),
            )

    ax2.set_xlim(0, 39.8)
    ax2.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax2.set_xlabel("Total Error Rate (% of $N = 3,144$ Items) by Failure Mechanism")
    ax2.set_title("(b) Mechanistic Off-Diagonal Error Transition Profile")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.5, zorder=1)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.13), ncol=2, frameon=True, fontsize=7.7)

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_both(fig, out_dir, "fig_condition_heatmap")


# ---------------------------------------------------------------------------
# FIGURE 4: 15-System Prior-Only Collapse & Isomorphic Rule-Inversion
# ---------------------------------------------------------------------------
def plot_ppai_counterfactual(models: dict[str, Any], out_dir: Path) -> None:
    rows = []
    for mslug, protos in models.items():
        base = protos.get("zero_shot") or protos.get("decision_model")
        if not base or "by_condition" not in base:
            continue
        bd = protos.get("belief_driven")
        pr = protos.get("prior_only_control")
        label, fam, rank_idx, _, _ = pretty_model(mslug)
        disp = f"$\\bigstar$ {label}" if "Jev" in label else label
        fc_em = base["by_condition"].get("full_context", {}).get("EM", 0.0)
        cx_st = base["by_condition"].get("counterintuitive_rule", {})
        cx_em = cx_st.get("EM", 0.0)
        pr_em = pr.get("EM", np.nan) if pr else np.nan
        cx_cm_b = cx_st.get("confusion_matrix", {}).get("B", {})
        n_cx = max(1, cx_st.get("n_total", 393))
        prior_override_pct = 100.0 * cx_cm_b.get("A", 0) / n_cx
        hesitation_cd_pct = 100.0 * (cx_cm_b.get("C", 0) + cx_cm_b.get("D", 0)) / n_cx
        bd_hesitation_pct = np.nan
        if bd and "by_condition" in bd:
            bd_cm_b = bd["by_condition"].get("counterintuitive_rule", {}).get("confusion_matrix", {}).get("B", {})
            bd_hesitation_pct = 100.0 * (bd_cm_b.get("C", 0) + bd_cm_b.get("D", 0)) / n_cx
        rows.append((rank_idx, fam, disp, pr_em, fc_em, cx_em, prior_override_pct, hesitation_cd_pct, bd_hesitation_pct))

    if not rows:
        return
    rows.sort(key=lambda r: r[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.5), sharey=True)
    y = np.arange(len(rows))
    h = 0.26

    pr_vals = [r[3] if not np.isnan(r[3]) else 0.0 for r in rows]
    has_pr = [not np.isnan(r[3]) for r in rows]
    pr_labeled = False
    for i, hp in enumerate(has_pr):
        if hp:
            ax1.barh(
                y[i] - h, pr_vals[i], height=h, color="#999999", alpha=0.85,
                label="Prior-Only Control (Rules Stripped)" if not pr_labeled else None,
            )
            pr_labeled = True
    ax1.barh(y, [r[4] for r in rows], height=h, color="#0072B2", alpha=0.90, label="Aligned Charter (Full Context)")
    ax1.barh(y + h, [r[5] for r in rows], height=h, color="#D55E00", alpha=0.90, label="Inverted Charter (Counterintuitive Rule)")
    ax1.axvline(37.5, color="#555555", linestyle=":", linewidth=1.0, label="Majority Baseline (37.5%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[2] for r in rows])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 106)
    ax1.set_xlabel("Exact-Match Accuracy (%)")
    ax1.set_title("(a) Prior-Only Collapse vs. Isomorphic Rule Inversion")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=True, fontsize=7.8)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)

    h2 = 0.34
    over_vals = [r[6] for r in rows]
    hes_vals = [r[7] for r in rows]
    ax2.axhspan(-0.5, 6.5, color="#F3F7F5", alpha=0.85, zorder=0)
    ax2.axhline(6.5, color="#888888", linestyle="--", linewidth=0.8, zorder=1)
    ax2.barh(y - h2 / 2, over_vals, height=h2, color="#CC79A7", alpha=0.92, label="Prior-Pull Override ($B \\rightarrow A$)", zorder=3)
    ax2.barh(y - h2 / 2, hes_vals, left=over_vals, height=h2, color="#E69F00", alpha=0.90, label="Zero-Shot / API Hesitation ($B \\rightarrow C/D$)", zorder=3)
    bd_labeled = False
    for i, r in enumerate(rows):
        if not np.isnan(r[8]):
            ax2.barh(
                y[i] + h2 / 2, r[8], height=h2, color="#009E73", alpha=0.88,
                label="Structured Belief Hesitation ($B \\rightarrow C/D$)" if not bd_labeled else None,
                zorder=3,
            )
            bd_labeled = True
        # Add crisp numeric value labels for non-frontier rows
        if i >= 7:
            prim_tot = over_vals[i] + hes_vals[i]
            if prim_tot >= 1.0:
                ax2.text(
                    prim_tot + 0.9, y[i] - h2 / 2, f"{prim_tot:.1f}%",
                    va="center", ha="left", fontsize=7.3,
                    fontweight="bold" if "Jev" in r[2] else "normal",
                    color="#7A1852" if "Jev" in r[2] else "#333333",
                )
            if not np.isnan(r[8]) and r[8] >= 1.0:
                ax2.text(
                    r[8] + 0.9, y[i] + h2 / 2, f"{r[8]:.1f}%",
                    va="center", ha="left", fontsize=7.3, color="#005A40",
                )

    ax2.text(
        41.0, 3.0,
        "Frontier Reasoning LLMs & Parallel-Decisions\n"
        "0.0%\u20130.3% Primary Error ($\\mathrm{PPAI} = 0.00\\%$)\n"
        "Near-Exact Polarity Invariance ($\\alpha \\rightarrow 0$)",
        ha="center", va="center", fontsize=8.1, color="#2D5A45",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#9DB8AC", lw=0.8),
        zorder=4,
    )

    max_err = max([r[6] + r[7] for r in rows] + [r[8] for r in rows if not np.isnan(r[8])] + [5.0])
    ax2.set_xlim(0, max_err * 1.15)
    ax2.set_xlabel("Error Rate on Inverted Charter (%) $\\leftarrow$ Stronger Rule Binding")
    ax2.set_title("(b) Task Recognition Override ($B\\rightarrow A$) vs. Hesitation ($B\\rightarrow C/D$)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=True, fontsize=7.8)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout()
    save_both(fig, out_dir, "fig_ppai_counterfactual")


# ---------------------------------------------------------------------------
# FIGURE 5: Selective Risk-Coverage Calibration (Jev & Decision APIs vs. LLMs)
# ---------------------------------------------------------------------------
def plot_risk_coverage(models: dict[str, Any], out_dir: Path) -> None:
    fig, (ax_hi, ax_all) = plt.subplots(1, 2, figsize=(13.2, 5.1))

    # Consistent color and marker encoding across BOTH panels!
    hi_featured = [
        ("typesafe-ai_jev-1.14.0", "decision_model", "-", "*", "#AA3377", 2.4, 8),
        ("microsoft_decision-1.1", "decision_model", "-", "o", "#CC79A7", 1.85, 6),
        ("parallel_parallel-decisions-fast", "decision_model", "-", "D", "#882255", 1.85, 7),
        ("zai_glm-4.6", "belief_driven", "--", "v", "#56B4E9", 1.65, 5),
        ("alibaba_qwen3.8-flash", "belief_driven", "--", "s", "#0072B2", 1.65, 5),
        ("alibaba_qwen3.8-27b", "belief_driven", "--", "^", "#004D80", 1.65, 5),
        ("alibaba_qwen4-max", "belief_driven", "-.", None, "#D55E00", 1.65, 6),
    ]

    all_featured = [
        ("openai_gpt-5.4-mini-2026-03-17", "belief_driven", "--", "s", "#009E73", 1.75, 5),
        ("google_gemini-2.5-flash-lite", "belief_driven", "--", "^", "#E69F00", 1.75, 5),
        ("openai_gpt-5.4-2026-03-05", "belief_driven", "-.", "o", "#2B7A78", 1.75, 5),
        ("zai_glm-4.6", "belief_driven", "--", "v", "#56B4E9", 1.65, 5),
        ("typesafe-ai_jev-1.14.0", "decision_model", "-", "*", "#AA3377", 2.4, 8),
        ("microsoft_decision-1.1", "decision_model", "-", "o", "#CC79A7", 1.85, 6),
        ("parallel_parallel-decisions-fast", "decision_model", "-", "D", "#882255", 1.85, 7),
    ]

    def _draw_panel(ax: plt.Axes, spec_list: list[tuple[str, str, str, str | None, str, float, int]], min_cov: float) -> float:
        my = 1.0
        for mslug, pkey, ls, mk, col, lw, zord in spec_list:
            st = models.get(mslug, {}).get(pkey)
            if not st:
                continue
            curve = st.get("selective_risk_coverage_curve")
            if curve and len(curve) >= 3:
                pts = sorted(
                    [(pt["coverage_pct"], pt["selective_risk_pct"]) for pt in curve if pt["coverage_pct"] >= min_cov - 3.0],
                    key=lambda z: z[0],
                )
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                my = max(my, max(ys))
                label, _, _, _, _ = pretty_model(mslug)
                tag = "Decision API" if pkey == "decision_model" else "Belief JSON"
                aurc = st.get("AURC_pct")
                aurc_str = f", AURC={aurc:.2f}%" if aurc is not None else ""
                msz = 6.8 if mk == "*" else 4.2
                ax.plot(
                    xs, ys, linestyle=ls, marker=mk, markersize=msz, linewidth=lw,
                    color=col, label=f"{label} ({tag}{aurc_str})", zorder=zord,
                )
        return my

    max_hi = _draw_panel(ax_hi, hi_featured, min_cov=48.0)
    ax_hi.annotate(
        "TypeSafe Jev-1.14:\n$2.67\\% \\rightarrow 0.46\\%$ risk at $82.7\\%$ cov.\n($0.00\\%$ error at $\\tau=0.95$)",
        xy=(82.7, 0.46),
        xytext=(51.5, 1.55),
        fontsize=7.6,
        fontweight="bold",
        color="#7A1852",
        arrowprops=dict(arrowstyle="->", color="#AA3377", lw=1.0),
        zorder=9,
    )
    ax_hi.annotate(
        "Mid-scale LLMs collapse near\n99.7%\u2013100% coverage at $\\tau=0.95$\n(verbalized overconfidence)",
        xy=(99.7, 3.55),
        xytext=(75.8, 4.30),
        fontsize=7.5,
        color="#004D80",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F8FB", edgecolor="#A5C4D9", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.95),
        zorder=9,
    )
    ax_hi.set_xlim(48.0, 101.6)
    ax_hi.set_ylim(-0.18, max(6.2, max_hi * 1.15))
    ax_hi.set_xlabel("Coverage (% Retained Above Confidence Threshold $\\tau$)")
    ax_hi.set_ylabel("Selective Error Risk (%) $\\leftarrow$ Lower is Safer")
    ax_hi.set_title("(a) High-Accuracy Calibration: Native Decision APIs vs. Mid-Scale LLMs")
    ax_hi.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2)
    ax_hi.grid(True, linestyle=":", alpha=0.5)

    max_all = _draw_panel(ax_all, all_featured, min_cov=48.0)
    ax_all.annotate(
        "Degenerate verbalized $p=1.0$ on 100% items\n(Gemini-2.5-Flash-Lite: flat 22.4% error)",
        xy=(100.0, 22.41),
        xytext=(52.0, 19.8),
        fontsize=7.6,
        color="#8C5800",
        arrowprops=dict(arrowstyle="->", color="#E69F00", lw=1.0),
        zorder=9,
    )
    ax_all.set_xlim(48.0, 101.8)
    ax_all.set_ylim(-0.7, max(28.5, max_all * 1.15))
    ax_all.set_xlabel("Coverage (% Retained Above Confidence Threshold $\\tau$)")
    ax_all.set_ylabel("Selective Error Risk (%)")
    ax_all.set_title("(b) Cross-Tier Span: Verbalized Overconfidence vs. Decision Models")
    ax_all.legend(loc="center left", bbox_to_anchor=(0.02, 0.46), frameon=True, framealpha=0.94, fontsize=7.2)
    ax_all.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    save_both(fig, out_dir, "fig_risk_coverage")


# ---------------------------------------------------------------------------
# FIGURE 1: Four-Stage Constant-Cardinality Symbolic Compilation Pipeline
# ---------------------------------------------------------------------------
def plot_pipeline_figure(out_dir: Path) -> None:
    """Journal-native scientific architecture diagram (large print-scale typography,
    restrained academic palette, proportional stacked partition, booktabs summary)."""
    fig, ax = plt.subplots(figsize=(10.8, 6.05))
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 58.2)
    ax.axis("off")

    # Restrained academic palette (slate ink + navy compiler + teal verification)
    INK = "#111827"
    SUBINK = "#334155"
    MUTED = "#475569"
    NAVY = "#1E3A5F"
    TEAL = "#1B6B68"
    REJECT = "#9B2C2C"
    RULE = "#CBD5E1"
    BORDER = "#475569"

    def rect_box(
        x: float, y: float, w: float, h: float,
        fc: str = "#FFFFFF", ec: str = BORDER, lw: float = 0.95,
        rounding: float = 0.25, ls: str = "-", zorder: int = 2,
    ) -> None:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={rounding}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        ))

    # =========================================================================
    # PANEL (a): Four-Stage Compilation & Verification Pipeline
    # =========================================================================
    ax.text(
        0.5, 56.1,
        "(a) Four-Stage Compilation and Verification Pipeline",
        ha="left", va="center", fontsize=12.0, fontweight="bold", color=INK,
    )

    # Top row: Source input box (left) & clean disjointness note (right)
    rect_box(0.5, 49.4, 58.5, 4.1, fc="#F8FAFC", ec="#64748B", lw=0.9, rounding=0.22)
    ax.text(
        29.75, 51.45,
        "Source: EconLogicQA (650 raw chains: 390 Train / 130 Val / 130 Test)",
        ha="center", va="center", fontsize=9.6, fontweight="bold", color=NAVY,
    )
    ax.annotate(
        "", xy=(10.2, 46.75), xytext=(10.2, 49.35),
        arrowprops=dict(arrowstyle="-|>,head_length=0.46,head_width=0.25", color=NAVY, lw=1.35),
        zorder=5,
    )
    ax.text(
        99.5, 51.45,
        "*Models in Stages 1–2 & 4 are disjoint\nfrom all 15 evaluated systems",
        ha="right", va="center", fontsize=9.0, style="italic", color=MUTED, linespacing=1.22,
    )

    # Four uniform architectural stage nodes with explicit units on every transition
    stages = [
        {
            "accent": NAVY,
            "title": "Stage 1: Screening",
            "body": "Select actionable workflows\n(GPT-6.2-Astra*)",
            "drop_txt": "Excluded: 190 chains\n(non-operational)",
            "edge_top": "460 chains",
            "edge_bot": "retained",
        },
        {
            "accent": NAVY,
            "title": "Stage 2: $4R\\times 4E$ Compiler",
            "body": "Entity abstraction;\n1 chain $\\to$ 8-item cohort",
            "drop_txt": None,  # No exclusion in Stage 2 (pure 1->8 expansion)
            "edge_top": "460 cohorts",
            "edge_bot": "(3,680 items)",
        },
        {
            "accent": TEAL,
            "title": "Stage 3: Anti-Shortcut",
            "body": "Leakage, authority scope\n& $I(|R|,|E|;Y)=0$ bits",
            "drop_txt": "Excluded: 44 cohorts\n(failed checks)",
            "edge_top": "416 cohorts",
            "edge_bot": "(3,328 items)",
        },
        {
            "accent": TEAL,
            "title": "Stage 4: Blind $8/8$ Gate",
            "body": "Kimi-K3.1-Pro $\\times$ GLM-5.3*\n99.55% pre-filter match",
            "drop_txt": "Excluded: 23 cohorts\n(<8/8 agreement)",
            "edge_top": None,
            "edge_bot": None,
        },
    ]

    box_w = 18.2
    box_h = 11.8
    box_y = 34.8
    gap = 8.73
    xs = [0.5 + i * (box_w + gap) for i in range(4)]

    for i, (x, st) in enumerate(zip(xs, stages)):
        # Crisp white stage box + thin top accent rule
        rect_box(x, box_y, box_w, box_h, fc="#FFFFFF", ec=BORDER, lw=0.95, rounding=0.22, zorder=2)
        ax.plot(
            [x + 0.3, x + box_w - 0.3],
            [box_y + box_h - 0.14, box_y + box_h - 0.14],
            color=st["accent"], lw=3.0, solid_capstyle="butt", zorder=4,
        )

        # Stage title & clean horizontal hairline divider
        ax.text(
            x + box_w / 2.0, box_y + box_h - 2.65, st["title"],
            ha="center", va="center", fontsize=9.35, fontweight="bold", color=st["accent"], zorder=4,
        )
        ax.plot(
            [x + 0.9, x + box_w - 0.9],
            [box_y + box_h - 4.55, box_y + box_h - 4.55],
            color="#E2E8F0", lw=0.8, zorder=3,
        )
        ax.text(
            x + box_w / 2.0, box_y + 3.55, st["body"],
            ha="center", va="center", fontsize=8.85, color=SUBINK, linespacing=1.34, zorder=4,
        )

        # Horizontal flow arrow + explicit unit labels (generous margin inside 8.73 gap)
        if i < 3:
            x_start = x + box_w + 0.45
            x_end = xs[i + 1] - 0.45
            y_mid = box_y + box_h / 2.0
            ax.annotate(
                "", xy=(x_end, y_mid), xytext=(x_start, y_mid),
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.23", color=INK, lw=1.4),
                zorder=5,
            )
            xc = (x_start + x_end) / 2.0
            ax.text(xc, y_mid + 2.1, st["edge_top"], ha="center", va="center", fontsize=8.25, fontweight="bold", color=INK, zorder=5)
            ax.text(xc, y_mid - 2.1, st["edge_bot"], ha="center", va="center", fontsize=7.85, color=MUTED, zorder=5)

        # Downward exclusion branches (red dashed arrows ONLY where items are excluded)
        cx = x + box_w / 2.0
        if i == 0 and st["drop_txt"]:
            ax.annotate(
                "", xy=(cx, 31.3), xytext=(cx, box_y - 0.15),
                arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.18", color=REJECT, lw=1.0, ls="--"),
                zorder=4,
            )
            ax.text(
                cx, 28.9, st["drop_txt"],
                ha="center", va="center", fontsize=8.35, fontweight="bold",
                color=REJECT, linespacing=1.22, zorder=4,
            )
        elif i == 2 and st["drop_txt"]:
            ax.annotate(
                "", xy=(cx, 31.3), xytext=(cx, box_y - 0.15),
                arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.18", color=REJECT, lw=1.0, ls="--"),
                zorder=4,
            )
            ax.text(
                cx, 28.9, st["drop_txt"],
                ha="center", va="center", fontsize=8.35, fontweight="bold",
                color=REJECT, linespacing=1.22, zorder=4,
            )
        elif i == 3:
            # Stage 4: left exclusion branch + right final retained output badge
            excl4_x = x + 0.45
            ax.annotate(
                "", xy=(excl4_x, 31.3), xytext=(excl4_x, box_y - 0.15),
                arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.18", color=REJECT, lw=1.0, ls="--"),
                zorder=4,
            )
            ax.text(
                excl4_x, 28.9, st["drop_txt"],
                ha="center", va="center", fontsize=8.35, fontweight="bold",
                color=REJECT, linespacing=1.22, zorder=4,
            )

            badge_x, badge_w = 88.8, 10.7
            ax.annotate(
                "", xy=(badge_x + badge_w / 2.0, 31.65), xytext=(badge_x + badge_w / 2.0, box_y - 0.15),
                arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.22", color=NAVY, lw=1.5),
                zorder=5,
            )
            rect_box(badge_x, 26.85, badge_w, 4.45, fc="#EEF2F7", ec=NAVY, lw=0.95, rounding=0.22, zorder=4)
            ax.text(
                badge_x + badge_w / 2.0, 29.08,
                "393 cohorts\n(3,144 items)",
                ha="center", va="center", fontsize=8.55, fontweight="bold",
                color=NAVY, linespacing=1.22, zorder=5,
            )

    # Full-width subtle horizontal rule separating Panel (a) from Panels (b)-(c)
    ax.plot([0.5, 99.5], [25.6, 25.6], color=RULE, lw=1.0, zorder=1)

    # =========================================================================
    # PANEL (b): Proportional Action & Sufficiency Partition (N = 3,144)
    # =========================================================================
    ax.text(
        0.5, 23.2,
        "(b) Final Benchmark Composition (393 Cohorts, $N = 3,144$)",
        ha="left", va="center", fontsize=11.3, fontweight="bold", color=INK,
    )

    bar_x0 = 0.5
    bar_w = 54.5
    bar_y = 13.6
    bar_h = 5.0

    # Top sufficiency brackets (37.5% Sufficient vs. 62.5% Insufficient)
    suff_x1 = bar_x0 + 0.375 * bar_w
    for bx0, bx1, lbl, col in [
        (bar_x0 + 0.15, suff_x1 - 0.35, "Sufficient: 37.5% (1,179)", NAVY),
        (suff_x1 + 0.35, bar_x0 + bar_w - 0.15, "Insufficient: 62.5% (1,965)", "#7C4A15"),
    ]:
        ax.plot([bx0, bx0, bx1, bx1], [19.2, 19.9, 19.9, 19.2], color=col, lw=1.05, zorder=3)
        ax.text((bx0 + bx1) / 2.0, 21.15, lbl, ha="center", va="center", fontsize=9.4, fontweight="bold", color=col)

    # Proportional stacked bar
    segments = [
        ("A", 0.125, "#2A7B76", "A\n12.5%", "A  Proceed (393):", "Full context (Axiom C3)"),
        ("B", 0.250, "#24527A", "B  25.0%\n(786)", "B  Do Not Proceed (786):", "Disqualifying fault (C3); Inverted charter (C4)"),
        ("C", 0.375, "#B77420", "C  37.5%\n(1,179)", "C  Request Info (1,179):", "Missing, ambiguous, or pending evidence (C2)"),
        ("D", 0.250, "#5B4A7D", "D  25.0%\n(786)", "D  Defer / Escalate (786):", "Missing rule or policy conflict (C1)"),
    ]
    cur_x = bar_x0
    for code, frac, col, in_lbl, _, _ in segments:
        sw = frac * bar_w
        ax.add_patch(plt.Rectangle(
            (cur_x, bar_y), sw, bar_h,
            facecolor=col, edgecolor="#FFFFFF", linewidth=1.4, zorder=3,
        ))
        ax.text(
            cur_x + sw / 2.0, bar_y + bar_h / 2.0, in_lbl,
            ha="center", va="center", fontsize=9.5 if code != "A" else 9.0,
            fontweight="bold", color="#FFFFFF", linespacing=1.15, zorder=4,
        )
        cur_x += sw

    # Clean single-column 4-row legend directly below the bar (large font, bold key + plain description)
    for idx, (_, _, lcol, _, lhead, ldesc) in enumerate(segments):
        ly = 10.6 - idx * 2.9
        ax.add_patch(plt.Rectangle((0.5, ly - 0.85), 1.45, 1.7, facecolor=lcol, edgecolor="none", zorder=3))
        ax.text(2.65, ly, f"{lhead} {ldesc}", ha="left", va="center", fontsize=9.15, color=INK, zorder=4)

    # =========================================================================
    # PANEL (c): Academic Booktabs Verification & Split Summary
    # =========================================================================
    tx0, tx1 = 59.0, 99.5
    ax.text(
        tx0, 23.2,
        "(c) Independent Audits & Split Integrity",
        ha="left", va="center", fontsize=11.3, fontweight="bold", color=INK,
    )

    # Booktabs rules
    ax.plot([tx0, tx1], [20.6, 20.6], color=INK, lw=1.35, zorder=3)
    ax.text(tx0 + 0.5, 18.85, "Audit / Property", ha="left", va="center", fontsize=9.6, fontweight="bold", color=INK)
    ax.text(tx1 - 0.5, 18.85, "Verified Result", ha="right", va="center", fontsize=9.6, fontweight="bold", color=INK)
    ax.plot([tx0, tx1], [17.1, 17.1], color=BORDER, lw=0.8, zorder=3)

    rows = [
        ("Blind 8/8 Gate", "100% agreement (3,144 / 3,144)"),
        ("Human Audit ($N=200$)", "95.5% match; 97.0% valid"),
        ("15-System Audit", "0 / 3,144 missed by all"),
        ("Leak-Free Splits", "220 Train / 83 Val / 90 Test"),
    ]
    for idx, (rk, rv) in enumerate(rows):
        ry = 14.5 - idx * 3.55
        if idx % 2 == 1:
            ax.add_patch(plt.Rectangle((tx0, ry - 1.65), tx1 - tx0, 3.3, facecolor="#F8FAFC", edgecolor="none", zorder=1))
        ax.text(tx0 + 0.5, ry, rk, ha="left", va="center", fontsize=9.5, fontweight="bold", color=NAVY, zorder=3)
        ax.text(tx1 - 0.5, ry, rv, ha="right", va="center", fontsize=9.5, color=INK, zorder=3)

    ax.plot([tx0, tx1], [2.1, 2.1], color=INK, lw=1.35, zorder=3)

    fig.tight_layout(pad=0.12)
    save_both(fig, out_dir, "fig_pipeline")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-json", type=Path, default=REPO_ROOT / "analysis" / "results" / "ipm_diagnostic_analysis_v3.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "analysis" / "figures")
    args = parser.parse_args()

    setup_style()
    data = json.loads(args.analysis_json.read_text(encoding="utf-8"))
    models = data.get("models", {})
    plot_pipeline_figure(args.out_dir)
    plot_sdt_plane(models, args.out_dir)
    plot_condition_heatmap(models, args.out_dir)
    plot_ppai_counterfactual(models, args.out_dir)
    plot_risk_coverage(models, args.out_dir)
    print(f"Exported 5 redesigned publication vector PDF + PNG figures to {args.out_dir}")


if __name__ == "__main__":
    main()
