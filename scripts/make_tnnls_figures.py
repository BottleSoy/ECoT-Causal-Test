#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate all 7 IEEE TNNLS figures purely on CPU from release/data/ JSON artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "out" / "tnnls_figures"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

MODEL_ORDER = [
    ("qwen35_4b_base", "Qwen3.5-4B-Base"),
    ("qwen35_4b", "Qwen3.5-4B (it)"),
    ("qwen38_27b", "Qwen3.8-27B"),
    ("gemma4_12b", "gemma-4-12B-it"),
    ("lfm25_24b_a2b", "LFM2.5-24B-A2B"),
]

MODEL_SHORT = {
    "qwen35_4b_base": "4B-Base",
    "qwen35_4b": "4B-it",
    "qwen38_27b": "27B",
    "gemma4_12b": "Gemma-12B",
    "lfm25_24b_a2b": "LFM-24B",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {pdf_path.name} & {png_path.name} -> {FIG_DIR}")


def _box(ax, x, y, w, h, text, fc="#F8FAFC", ec="#334155", lw=1.0, fs=6.8, bold=False, tc="#0F172A"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs,
        fontweight="bold" if bold else "normal", color=tc,
        linespacing=1.25,
    )
    return patch


def _arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.1, style="-|>", ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=10,
        linewidth=lw, color=color, linestyle=ls,
    )
    ax.add_patch(arr)


def make_fig1_framework() -> None:
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.6, 3.6))
    for ax in (axL, axR):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # (a) Dual-channel causal pathways (READ vs REDEEM) & intervention timing
    axL.text(0.5, 0.98, "(a) Dual Causal Pathways (READ vs. REDEEM) & Timing", ha="center", va="top",
             fontsize=9.3, fontweight="bold", color="#0F172A")

    _box(axL, 0.02, 0.57, 0.24, 0.25,
         "External Constraint\n$C_{\\mathrm{ext}}$ (positions $P_{\\mathrm{ext}}$)\nPrompt numbers",
         fc="#EFF6FF", ec="#2563EB", bold=True, fs=6.6)
    _box(axL, 0.36, 0.68, 0.28, 0.20,
         "READ Pathway\n$C_{\\mathrm{ext}} \\to h_B$ (body state)\nEncodes task context",
         fc="#ECFDF5", ec="#059669", fs=6.5)
    _box(axL, 0.36, 0.40, 0.28, 0.21,
         "REDEEM Bypass\nAttn KV + GDN $\\beta$-gate\nDrives early convergence",
         fc="#FEF2F2", ec="#DC2626", fs=6.5)
    _box(axL, 0.74, 0.54, 0.24, 0.24,
         "External Effect $E$\n(Exit / Answer)\nCollapsed distribution",
         fc="#FFF7ED", ec="#D97706", bold=True, fs=6.6)

    _box(axL, 0.02, 0.05, 0.96, 0.23,
         "Timing Distinction: Counterfactual $v_{\\mathrm{ext}} \\propto \\mathbb{E}[h_t - h_t^{ab}]$ tracks collapsed cuts\n"
         "($H \\approx 0.00085$ at high projection); post-commitment suppression $h' = (I - v_{\\mathrm{ext}}v_{\\mathrm{ext}}^\\top)h$\n"
         "cannot reopen collapsed branches; exploration levers must act pre-commitment.",
         fc="#F8FAFC", ec="#64748B", fs=6.5)

    _arrow(axL, 0.26, 0.74, 0.36, 0.78, color="#059669")
    _arrow(axL, 0.26, 0.64, 0.36, 0.51, color="#DC2626")
    _arrow(axL, 0.64, 0.77, 0.74, 0.70, color="#059669")
    _arrow(axL, 0.64, 0.51, 0.74, 0.61, color="#DC2626")
    axL.text(0.50, 0.33, "$\\times$ Post-commitment suppression of $v_{\\mathrm{ext}}$ fails to reopen exploration",
             ha="center", va="center", fontsize=6.5, color="#B91C1C", fontweight="bold")

    # (b) Three-way validity separation + 4-level construct hierarchy
    axR.text(0.5, 0.98, "(b) Three-Way Validity Separation & Construct Hierarchy", ha="center", va="top",
             fontsize=9.3, fontweight="bold", color="#0F172A")

    _box(axR, 0.015, 0.62, 0.285, 0.27,
         "1. Marker (M)\nLOQO + Disjoint\n5/5 $\\rho_{\\mathrm{ext}} < 0$",
         fc="#EFF6FF", ec="#2563EB", fs=6.5, bold=True)
    _box(axR, 0.355, 0.62, 0.290, 0.27,
         "2. Engagement (E)\nPer-forward audit\n$>99.87\\%$ removed",
         fc="#F0FDF4", ec="#16A34A", fs=6.5, bold=True)
    _box(axR, 0.700, 0.62, 0.285, 0.27,
         "3. Outcome (O)\n4/4 CIs cross zero\nGemma/Base failures",
         fc="#FEF2F2", ec="#DC2626", fs=6.5, bold=True)

    _arrow(axR, 0.30, 0.755, 0.355, 0.755, color="#64748B", ls="--")
    _arrow(axR, 0.645, 0.755, 0.70, 0.755, color="#64748B", ls="--")
    axR.text(0.327, 0.83, "$\\not\\Rightarrow$", ha="center", va="center", fontsize=9.5, color="#DC2626", fontweight="bold")
    axR.text(0.672, 0.83, "$\\not\\Rightarrow$", ha="center", va="center", fontsize=9.5, color="#DC2626", fontweight="bold")

    levels = [
        (0.015, 0.45, 0.97, 0.11, "L1 Concentration: Control-free $H_t$, purity $\\phi_t$ (cut & $\\|h\\|$ confounded)", "#F8FAFC", "#475569"),
        (0.015, 0.315, 0.97, 0.11, "L2 Lexical Diversity: Pairwise Jaccard over $K$ samples (gibberish/exit bias)", "#FFFBEB", "#D97706"),
        (0.015, 0.18, 0.97, 0.11, "L3 Semantic Strategy: Distinct solution paths (requires full-text audit)", "#ECFDF5", "#059669"),
        (0.015, 0.045, 0.97, 0.11, "L4 Downstream Quality: Accuracy, termination, repetition (untested for gain)", "#EFF6FF", "#2563EB"),
    ]
    for x, y, w, h, txt, fc, ec in levels:
        _box(axR, x, y, w, h, txt, fc=fc, ec=ec, fs=6.4)

    fig.tight_layout(w_pad=1.0)
    save_fig(fig, "fig1_framework")


def make_fig2_theory_and_rebound() -> None:
    nc_raw = json.loads((DATA_DIR / "results/q1_norm_control_baseline.json").read_text(encoding="utf-8"))["rows"]
    fire_rows = [r for r in nc_raw if r["arm"] == "replace" and r["kind"] == "fire"]
    nofire_rows = [r for r in nc_raw if r["arm"] == "replace" and r["kind"] == "nofire"]
    fire_base_H = float(np.mean([r["base_H"] for r in fire_rows]))
    fire_base_phi = float(np.mean([r["base_phi"] for r in fire_rows]))
    nofire_base_H = float(np.mean([r["base_H"] for r in nofire_rows]))
    nofire_base_phi = float(np.mean([r["base_phi"] for r in nofire_rows]))

    rep = json.loads((DATA_DIR / "results/stage0_expanded_report_v2.json").read_text(encoding="utf-8"))
    cells = {c["model"]: c for c in rep["samples"]["cells"] if c["analysis"] == "crossfit" and c["partition"] == "disjoint"}

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.4, 2.85))

    # (a) Softmax entropy-locked gradient bound vs exact Simpson impurity 1 - sum(p^2)
    eps = np.logspace(-5.3, -0.35, 300)  # eps = 1 - p_max
    p_top = 1.0 - eps

    def entropy_and_impurity(p_max, k_eff):
        rem = (1.0 - p_max) / (k_eff - 1)
        H_val = -(p_max * np.log(p_max) + (k_eff - 1) * rem * np.log(rem))
        purity = p_max ** 2 + (k_eff - 1) * (rem ** 2)
        return H_val, 1.0 - purity

    h_k2, imp_k2 = entropy_and_impurity(p_top, 2)
    h_k10, imp_k10 = entropy_and_impurity(p_top, 10)

    axL.loglog(imp_k2, 2.0 * h_k2, color="#2563EB", lw=1.6, label="$2H$ ($K=2$)")
    axL.loglog(imp_k10, 2.0 * h_k10, color="#60A5FA", lw=1.2, ls="--", label="$2H$ ($K=10$)")
    axL.loglog(imp_k2, h_k2, color="#0F766E", lw=1.2, ls=":", label="$H$ ($K=2$)")
    axL.axvspan(1e-5, 5e-3, color="#FEE2E2", alpha=0.55, label="Dead zone")
    axL.axvspan(5e-2, 0.55, color="#ECFDF5", alpha=0.55, label="Unsaturated")

    axL.scatter([1.0 - fire_base_phi], [2.0 * fire_base_H], color="#DC2626", s=36, zorder=6, marker="o")
    axL.annotate(
        f"High-proj base\n$H={fire_base_H:.5f}$\n$2H={2*fire_base_H:.4f}$",
        xy=(1.0 - fire_base_phi, 2.0 * fire_base_H),
        xytext=(7e-4, 0.00014),
        fontsize=6.6, color="#991B1B", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.8),
    )

    axL.scatter([1.0 - nofire_base_phi], [2.0 * nofire_base_H], color="#059669", s=36, zorder=6, marker="D")
    axL.annotate(
        f"Low-proj base\n$H={nofire_base_H:.3f}$",
        xy=(1.0 - nofire_base_phi, 2.0 * nofire_base_H),
        xytext=(0.015, 2.2),
        fontsize=6.6, color="#065F46", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.8),
    )

    axL.set_xlabel("Impurity $1 - \\phi = 1 - \\sum \\tilde{p}_j^2$ (log scale)", fontsize=7.4)
    axL.set_ylabel("Entropy & $\\ell_1$ bound $2H$", fontsize=7.6)
    axL.set_xlim(1e-5, 0.55)
    axL.set_ylim(8e-5, 10)
    axL.tick_params(labelsize=7.0)
    axL.set_title("(a) Softmax Entropy Bound & Dead Zone (Prop. 2)", fontsize=8.0, fontweight="bold")
    axL.legend(loc="upper left", fontsize=6.1, frameon=True, ncol=1)
    axL.grid(True, which="both", ls="--", alpha=0.25)

    # (b) Empirical 4-model cross-step rebound
    m_order = [
        ("qwen35_4b_base", "4B-Base"),
        ("qwen35_4b", "4B-it"),
        ("qwen38_27b", "27B"),
        ("lfm25_24b_a2b", "LFM-24B"),
    ]
    pf_b_means, pf_a_means, s1_b_means, gen_b_means = [], [], [], []
    for m_key, _ in m_order:
        samps = cells[m_key]["engagement"]["samples"]
        pf_b, pf_a, s1_b, g_b = [], [], [], []
        for s in samps:
            for idx, r in enumerate(s["per_forward"]):
                if r["phase"] == "prefill":
                    pf_b.append(r["before_abs"])
                    pf_a.append(r["after_abs"])
                else:
                    g_b.append(r["before_abs"])
                    if idx == 1:
                        s1_b.append(r["before_abs"])
        pf_b_means.append(float(np.mean(pf_b)))
        pf_a_means.append(float(np.mean(pf_a)))
        s1_b_means.append(float(np.mean(s1_b)))
        gen_b_means.append(float(np.mean(g_b)))

    x = np.arange(len(m_order), dtype=float)
    w = 0.19
    axR.bar(x - 1.5 * w, pf_b_means, width=w, color="#1D4ED8", label="Prefill before")
    axR.bar(x - 0.5 * w, pf_a_means, width=w, color="#93C5FD", edgecolor="#1D4ED8", lw=0.6, label="Prefill after")
    axR.bar(x + 0.5 * w, s1_b_means, width=w, color="#DC2626", label="Step-1 before")
    axR.bar(x + 1.5 * w, gen_b_means, width=w, color="#F59E0B", label="Gen mean before")

    for i in range(len(m_order)):
        ratio = s1_b_means[i] / pf_a_means[i]
        axR.text(
            x[i] + 0.5 * w,
            s1_b_means[i] * 1.28,
            f"{ratio:,.0f}$\\times$",
            ha="center", va="bottom", fontsize=6.5, color="#991B1B", fontweight="bold",
        )

    axR.set_yscale("log")
    axR.set_ylim(2e-4, 4e3)
    axR.set_xticks(x, [lbl for _, lbl in m_order], fontsize=7.4)
    axR.tick_params(axis="y", labelsize=7.0)
    axR.set_ylabel("Mean $|h_t^\\top v_{\\mathrm{ext}}|$ (log scale)", fontsize=7.6)
    axR.set_xlabel("Model (144 suppressed continuations each)", fontsize=7.6)
    axR.set_title("(b) Cross-Step Rebound at Step 1", fontsize=8.2, fontweight="bold")
    axR.legend(loc="upper right", fontsize=6.3, frameon=True, ncol=2)
    axR.grid(True, axis="y", which="both", ls="--", alpha=0.25)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig2_theory_and_rebound")


def make_fig3_norm_control_and_exit() -> None:
    nc = json.loads((DATA_DIR / "results/q1_single_model_result_summary.json").read_text(encoding="utf-8"))["norm_control"]
    exp_sum = json.loads((DATA_DIR / "summaries/expanded_crossfit_disjoint.json").read_text(encoding="utf-8"))
    data = {
        m: [it for it in exp_sum["model_records"][m]["items"] if it.get("status") == "complete"]
        for m, _ in MODEL_ORDER
    }

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.4, 2.85))

    # (a) Matched-prefix equal-norm selection-bias control
    arms = ["Base", "Forward", "Random", "Negated", "Target"]
    fire_vals = [
        nc["replace_fire"]["base_H"],
        nc["replace_fire"]["H"],
        nc["random_fire"]["H"],
        nc["negate_fire"]["H"],
        nc["mark_only_fire"]["H"],
    ]
    nofire_vals = [
        nc["replace_nofire"]["base_H"],
        nc["replace_nofire"]["H"],
        nc["random_nofire"]["H"],
        nc["negate_nofire"]["H"],
        nc["mark_only_nofire"]["H"],
    ]
    x = np.arange(len(arms))
    w = 0.36
    b1 = axL.bar(x - w / 2, fire_vals, w, label="High-proj ($n=12$, collapsed)", color="#DC2626", alpha=0.88)
    b2 = axL.bar(x + w / 2, nofire_vals, w, label="Low-proj ($n=8$, quiet)", color="#2563EB", alpha=0.88)
    for rect, val in zip(b1, fire_vals):
        axL.text(rect.get_x() + rect.get_width() / 2, val + 0.015, f"{val:.5f}",
                 ha="center", va="bottom", fontsize=5.4, color="#991B1B", rotation=32)
    for rect, val in zip(b2, nofire_vals):
        axL.text(rect.get_x() + rect.get_width() / 2, val + 0.015, f"{val:.3f}",
                 ha="center", va="bottom", fontsize=6.4, color="#1E3A8A")
    axL.set_xticks(x, arms, fontsize=7.2)
    axL.tick_params(axis="y", labelsize=6.9)
    axL.set_ylabel("Control-free entropy $H_t$", fontsize=7.5)
    axL.set_ylim(0, 0.85)
    axL.set_title("(a) Equal-Norm Selection-Bias Probe (4B-Base)", fontsize=8.0, fontweight="bold")
    axL.legend(loc="upper left", fontsize=6.3, frameon=True)
    axL.grid(axis="y", ls="--", alpha=0.3)

    # (b) Segmented entropy vs spontaneous exit rate across 5 models
    x2 = np.arange(len(MODEL_ORDER))
    h_pos = [np.mean([it["H_pos"] for it in data[m] if it.get("H_pos") is not None]) for m, _ in MODEL_ORDER]
    h_neg = [np.mean([it["H_neg"] for it in data[m] if it.get("H_neg") is not None]) for m, _ in MODEL_ORDER]
    exits = [np.mean([1.0 if it.get("exited") else 0.0 for it in data[m]]) * 100.0 for m, _ in MODEL_ORDER]
    w2 = 0.34
    axR.bar(x2 - w2 / 2, h_neg, w2, label="$H(\\mathrm{proj}\\leq 0)$", color="#3B82F6", alpha=0.85)
    axR.bar(x2 + w2 / 2, h_pos, w2, label="$H(\\mathrm{proj}>0)$", color="#EF4444", alpha=0.85)
    axR.set_xticks(x2, [MODEL_SHORT[m] for m, _ in MODEL_ORDER], fontsize=7.0)
    axR.tick_params(axis="y", labelsize=6.9)
    axR.set_ylabel("Mean control-free $H_t$", fontsize=7.5)
    axR.set_ylim(0, 0.86)
    axR_r = axR.twinx()
    axR_r.plot(x2, exits, color="#0F766E", marker="D", ms=4.5, lw=1.4, label="Exit rate (%)")
    for i, ex in enumerate(exits):
        axR_r.text(i, ex + 4.5, f"{ex:.1f}%", ha="center", va="bottom", fontsize=6.3, color="#0F766E", fontweight="bold")
    axR_r.set_ylabel("Spontaneous exit (%)", fontsize=7.4, color="#0F766E")
    axR_r.tick_params(axis="y", labelsize=6.9)
    axR_r.set_ylim(-5, 118)
    axR.set_title("(b) Segmented Entropy vs. Behavioral Exit", fontsize=8.0, fontweight="bold")
    h1, l1 = axR.get_legend_handles_labels()
    h2, l2 = axR_r.get_legend_handles_labels()
    axR.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.1, frameon=True, ncol=2)
    axR.grid(axis="y", ls="--", alpha=0.3)

    fig.tight_layout(w_pad=1.3)
    save_fig(fig, "fig3_norm_control_and_exit")


def make_fig4_primary_and_heterogeneity() -> None:
    rep = json.loads((DATA_DIR / "results/stage0_expanded_report_v2.json").read_text(encoding="utf-8"))
    cells = {c["model"]: c for c in rep["core"]["cells"] if c["analysis"] == "crossfit" and c["partition"] == "disjoint"}

    exp_sum = json.loads((DATA_DIR / "summaries/expanded_crossfit_disjoint.json").read_text(encoding="utf-8"))
    data = {
        m: [it for it in exp_sum["model_records"][m]["items"] if it.get("status") == "complete"]
        for m, _ in MODEL_ORDER
    }

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.4, 2.85))

    y = np.arange(len(MODEL_ORDER), dtype=float)
    specs = [
        ("sp_ext", -0.16, "o", "#2166ac", "$\\rho_{\\mathrm{ext}}$ (raw)"),
        ("sp_ext_partial_cut_hnorm", 0.16, "s", "#b2182b", "Joint control (cut + $\\|h\\|$)"),
    ]
    bounds = [0.0]
    for key, offset, marker, color, label in specs:
        means, lo_e, hi_e = [], [], []
        for m, _ in MODEL_ORDER:
            pt = cells[m]["metrics"][key]
            mu, lo, hi = pt["mean"], pt["ci95"]["low"], pt["ci95"]["high"]
            means.append(mu)
            lo_e.append(mu - lo)
            hi_e.append(hi - mu)
            bounds.extend([lo, hi])
        axL.errorbar(
            means, y + offset, xerr=[lo_e, hi_e],
            fmt=marker, color=color, ecolor=color, elinewidth=1.2,
            capsize=2.8, ms=4.2, ls="none", label=label,
        )
    span = max(bounds) - min(bounds)
    axL.set_xlim(min(bounds) - 0.06 * span, max(bounds) + 0.06 * span)
    axL.axvline(0.0, color="black", lw=0.8, ls="--")
    yticks = [f"{MODEL_SHORT[m]} (n={cells[m]['metrics']['sp_ext']['n_questions']})" for m, _ in MODEL_ORDER]
    axL.set_yticks(y, yticks, fontsize=7.2)
    axL.invert_yaxis()
    axL.tick_params(axis="x", labelsize=7.0)
    axL.set_xlabel("Mean Spearman $\\rho$ (95% bootstrap CI)", fontsize=7.6)
    axL.set_title("(a) Primary Cross-Model Association", fontsize=8.2, fontweight="bold")
    axL.legend(loc="center right", fontsize=6.4, frameon=True)
    axL.grid(axis="x", ls="--", alpha=0.3)

    rng = np.random.default_rng(20261202)
    x = np.arange(len(MODEL_ORDER))
    for i, (m, _) in enumerate(MODEL_ORDER):
        items = data[m]
        exts = np.array([it["sp_ext"] for it in items])
        tots = np.array([it["sp_total"] for it in items])
        rands = np.array([it["sp_rand"] for it in items])
        j1 = rng.uniform(-0.09, 0.09, size=exts.size)
        j2 = rng.uniform(-0.09, 0.09, size=tots.size)
        axR.scatter(i - 0.17 + j1, exts, s=11, color="#2563EB", alpha=0.55, label="$\\rho_{\\mathrm{ext}}$" if i == 0 else None)
        axR.scatter(i + 0.17 + j2, tots, s=11, color="#D97706", alpha=0.55, marker="^", label="$\\rho_{\\mathrm{total}}$" if i == 0 else None)
        axR.errorbar(i - 0.17, exts.mean(), yerr=exts.std() / np.sqrt(exts.size) * 1.96, fmt="o", color="#1E3A8A", ms=4.2, capsize=2.2, lw=1.2)
        axR.errorbar(i + 0.17, tots.mean(), yerr=tots.std() / np.sqrt(tots.size) * 1.96, fmt="^", color="#92400E", ms=4.2, capsize=2.2, lw=1.2)
        axR.plot([i - 0.25, i + 0.25], [rands.mean(), rands.mean()], color="#64748B", lw=1.2, ls=":", label="$\\bar{\\rho}_{\\mathrm{rand}}$" if i == 0 else None)
        if m == "qwen35_4b_base":
            pos_items = sorted([it for it in items if it["sp_ext"] > 0], key=lambda z: z["pi"])
            offsets = [(-0.34, 0.14), (0.04, 0.14)]
            for idx_p, it in enumerate(pos_items):
                dx, dy = offsets[idx_p % 2]
                axR.annotate(f"q{it['pi']}", (i - 0.17, it["sp_ext"]), xytext=(i + dx, it["sp_ext"] + dy),
                             fontsize=6.4, color="#B91C1C", arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.7))

    axR.axhline(0.0, color="#0F172A", lw=0.8, ls="--", alpha=0.6)
    axR.set_xticks(x, [MODEL_SHORT[m] for m, _ in MODEL_ORDER], fontsize=7.0)
    axR.tick_params(axis="y", labelsize=7.0)
    axR.set_ylabel("Per-question Spearman $\\rho$", fontsize=7.6)
    axR.set_ylim(-0.92, 1.02)
    axR.set_title("(b) Axis Dissociation (119 Pairs)", fontsize=8.2, fontweight="bold")
    axR.legend(loc="lower right", fontsize=6.4, frameon=True, ncol=3)
    axR.grid(axis="y", ls="--", alpha=0.3)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig4_primary_and_heterogeneity")


def make_fig5_trajectory_and_calibration() -> None:
    exp_sum = json.loads((DATA_DIR / "summaries/expanded_crossfit_disjoint.json").read_text(encoding="utf-8"))
    it_item = next(x for x in exp_sum["model_records"]["qwen35_4b"]["items"] if x["pi"] == 0)

    res_dir = DATA_DIR / "results"
    cal_files = {
        "qwen35_4b_base": res_dir / "expD_cal2x2_n24_qwen35_4b_base.json",
        "qwen35_4b": res_dir / "expD_cal2x2_n24_qwen35_4b.json",
        "qwen38_27b": res_dir / "expD_cal2x2_n24_qwen38_27b.json",
        "gemma4_12b": res_dir / "expD_cal2x2_n24_gemma4_12b.json",
        "lfm25_24b_a2b": res_dir / "expD_cal2x2_n24_lfm25_24b_a2b.json",
    }
    cal_data = {m: json.loads(p.read_text(encoding="utf-8"))["cells"] for m, p in cal_files.items()}

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.4, 2.85), gridspec_kw={"width_ratios": [1.18, 1.0]})

    ser = it_item["series"]
    cuts = np.array([p["cut"] for p in ser], dtype=float)
    H = np.array([p["H"] for p in ser], dtype=float)
    pe = np.array([p["pe"] for p in ser], dtype=float)
    pt = np.array([p["pt"] for p in ser], dtype=float)
    pe_z = (pe - pe.mean()) / (pe.std() + 1e-12)
    pt_z = (pt - pt.mean()) / (pt.std() + 1e-12)

    l1, = axL.plot(cuts, pe_z, color="#2563EB", lw=1.2, label="$z(h_t^\\top v_{\\mathrm{ext}})$")
    l2, = axL.plot(cuts, pt_z, color="#D97706", lw=1.0, ls="--", alpha=0.88, label="$z(h_t^\\top v_{\\mathrm{total}})$")
    axL.axhline(0.0, color="#94A3B8", lw=0.6, ls=":")
    axL.set_ylabel("Standardized projection (z)", fontsize=7.5)
    axL.set_ylim(-3.1, 3.1)
    axL.set_xlabel("Prefix replay cut (token index)", fontsize=7.5)
    axL.tick_params(labelsize=6.9)

    ax_r = axL.twinx()
    l3, = ax_r.plot(cuts, H, color="#DC2626", lw=1.0, alpha=0.78, label="$H_t$ (right)")
    ax_r.fill_between(cuts, 0, H, color="#DC2626", alpha=0.08)
    ax_r.set_ylabel("Entropy $H_t$", fontsize=7.5, color="#B91C1C")
    ax_r.set_ylim(-0.05, max(2.2, H.max() * 1.15))
    ax_r.tick_params(labelsize=6.9)
    axL.set_title(f"(a) Q0 Trajectory (4B-it: $\\rho_{{\\mathrm{{ext}}}}={it_item['sp_ext']:.3f}$)", fontsize=8.0, fontweight="bold")
    lines = [l1, l2, l3]
    axL.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=6.1, frameon=True, ncol=3)
    axL.grid(axis="x", ls="--", alpha=0.25)

    cols = [
        ("legacy-in-sample__legacy-overlap", "In-sample\nOverlap"),
        ("legacy-in-sample__disjoint", "In-sample\nDisjoint"),
        ("crossfit__legacy-overlap", "LOQO\nOverlap"),
        ("crossfit__disjoint", "LOQO\nDisjoint"),
    ]
    values = np.zeros((len(MODEL_ORDER), len(cols)), dtype=float)
    for i, (m, _) in enumerate(MODEL_ORDER):
        for j, (ckey, _) in enumerate(cols):
            values[i, j] = cal_data[m][ckey]["sp_ext"]["mean"]
    limit = max(float(np.max(np.abs(values))), 1e-12)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    cmap = plt.get_cmap("RdBu_r").copy()
    im = axR.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    axR.set_xticks(np.arange(len(cols)), [c[1] for c in cols], fontsize=6.8)
    axR.set_yticks(np.arange(len(MODEL_ORDER)), [MODEL_SHORT[m] for m, _ in MODEL_ORDER], fontsize=7.0)
    for i in range(len(MODEL_ORDER)):
        for j in range(len(cols)):
            v = values[i, j]
            tc = "white" if abs(v) > 0.58 * limit else "black"
            axR.text(j, i, f"{v:.3f}", ha="center", va="center", color=tc, fontsize=6.8)
    axR.set_title("(b) Full 2x2 Calibration (119 Pairs, N=24)", fontsize=8.0, fontweight="bold")
    cbar = fig.colorbar(im, ax=axR, shrink=0.86, pad=0.03)
    cbar.ax.tick_params(labelsize=6.6)
    cbar.set_label("Mean $\\rho_{\\mathrm{ext}}$", fontsize=7.2)

    fig.tight_layout(w_pad=1.3)
    save_fig(fig, "fig5_trajectory_and_calibration")


def make_fig6_intervention_audit() -> None:
    rep = json.loads((DATA_DIR / "results/stage0_expanded_report_v2.json").read_text(encoding="utf-8"))
    cells_eng = {c["model"]: c["engagement"]["summary"] for c in rep["samples"]["cells"]}
    cells_samp = {c["model"]: c for c in rep["samples"]["cells"] if c["analysis"] == "crossfit" and c["partition"] == "disjoint"}
    expA = json.loads((DATA_DIR / "results/expA_l3_taxonomy.json").read_text(encoding="utf-8"))["models"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.4, 2.8))

    s_models = ["qwen35_4b_base", "qwen35_4b", "qwen38_27b", "lfm25_24b_a2b"]
    s_labels = [MODEL_SHORT[m] for m in s_models]
    before_means = [cells_eng[m]["before_abs_mean"] for m in s_models]
    after_means = [cells_eng[m]["after_abs_mean"] for m in s_models]
    ratios = [cells_eng[m]["after_abs_sum_over_before_abs_sum"] * 100.0 for m in s_models]

    x = np.arange(len(s_models))
    w = 0.35
    b1 = axL.bar(x - w / 2, before_means, w, label="Before $|h^\\top v_{\\mathrm{ext}}|$", color="#0F766E", alpha=0.88)
    b2 = axL.bar(x + w / 2, after_means, w, label="After $|h'^\\top v_{\\mathrm{ext}}|$", color="#94A3B8", alpha=0.92)
    axL.set_yscale("log")
    axL.set_ylim(2e-4, 350)
    for i, (rb, ra, rpct) in enumerate(zip(b1, b2, ratios)):
        axL.text(rb.get_x() + rb.get_width() / 2, before_means[i] * 1.2, f"{before_means[i]:.2f}",
                 ha="center", va="bottom", fontsize=6.4, color="#115E59")
        axL.text(ra.get_x() + ra.get_width() / 2, after_means[i] * 1.25, f"{after_means[i]:.4f}\n({rpct:.3f}%)",
                 ha="center", va="bottom", fontsize=6.0, color="#334155")
    axL.set_xticks(x, s_labels, fontsize=7.2)
    axL.tick_params(axis="y", labelsize=6.9)
    axL.set_ylabel("Mean $|h^\\top v_{\\mathrm{ext}}|$ (log)", fontsize=7.5)
    axL.set_title("(a) Aggregate Removal (>99.87%, Med. >99.90%)", fontsize=7.8, fontweight="bold")
    axL.legend(loc="upper left", fontsize=6.4, frameon=True, ncol=2)
    axL.grid(axis="y", ls="--", alpha=0.28)

    s_order = ["qwen35_4b_base", "qwen35_4b", "qwen38_27b", "lfm25_24b_a2b", "gemma4_12b"]
    y = np.arange(len(s_order), dtype=float)
    bounds = [0.0]
    labels = []
    for idx, m in enumerate(s_order):
        if m == "gemma4_12b":
            labels.append("Gemma-12B (excluded)")
            axR.text(0.0, idx, "Gibberish collapse (L3 +0.110, excluded)", va="center", ha="center",
                     fontsize=6.3, color="#B91C1C", style="italic")
            continue
        c = cells_samp[m]
        pt = c["deltas"]["delta_suppress_minus_nofire"]
        mu, lo, hi = pt["mean"], pt["ci95"]["low"], pt["ci95"]["high"]
        bounds.extend([lo, hi])
        axR.errorbar([mu], [idx - 0.14], xerr=[[mu - lo], [hi - mu]], fmt="o", color="#2166ac", ecolor="#2166ac",
                     capsize=2.5, elinewidth=1.15, ms=4.0, ls="none", label="L2 Lexical (Jaccard)" if idx == 0 else None)

        sem = expA[m]["l3_semantic_cosine_dist"]["delta_supp_lo"]
        smu, slo, shi = sem["mean"], sem["ci_lo"], sem["ci_hi"]
        bounds.extend([slo, shi])
        axR.errorbar([smu], [idx + 0.14], xerr=[[smu - slo], [shi - smu]], fmt="s", color="#b2182b", ecolor="#b2182b",
                     capsize=2.5, elinewidth=1.15, ms=3.8, ls="none", label="L3 Semantic (cosine)" if idx == 0 else None)

        if m == "qwen35_4b_base":
            h_all = c["health"]["all"]
            labels.append(f"{MODEL_SHORT[m]} (n={pt['n_questions']}; {h_all['n_degenerate_true']} deg.)")
        else:
            labels.append(f"{MODEL_SHORT[m]} (n={pt['n_questions']})")
    axR.set_yticks(y, labels, fontsize=6.9)
    axR.get_yticklabels()[-1].set_color("#777777")
    axR.set_ylim(len(s_order) - 1 + 0.55, -0.95)
    axR.axhline(len(s_order) - 1.5, color="#bbbbbb", lw=0.8)
    axR.axvline(0.0, color="black", lw=0.8, ls="--")
    span = max(bounds) - min(bounds)
    axR.set_xlim(min(bounds) - 0.06 * span, max(bounds) + 0.12 * span)
    axR.tick_params(axis="x", labelsize=6.9)
    axR.set_xlabel("$\\Delta$ Diversity (suppress $-$ low-proj, 95% CI)", fontsize=7.4)
    axR.set_title("(b) L2 Lexical & L3 Semantic Diversity Delta", fontsize=7.9, fontweight="bold")
    axR.legend(loc="upper center", fontsize=6.1, frameon=True, ncol=2)
    axR.grid(axis="x", ls="--", alpha=0.3)

    fig.tight_layout(w_pad=1.3)
    save_fig(fig, "fig6_intervention_audit")


def make_fig7_direction_control_and_gsm8k() -> None:
    rev = DATA_DIR / "results"
    eb_base = json.loads((rev / "expB_dir_control_qwen35_4b_base.json").read_text(encoding="utf-8"))
    eb_it = json.loads((rev / "expB_dir_control_qwen35_4b.json").read_text(encoding="utf-8"))
    gsm = json.loads((rev / "expC_gsm8k_summary.json").read_text(encoding="utf-8"))
    ea2 = json.loads((rev / "expA2_l3_extra.json").read_text(encoding="utf-8"))

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(7.4, 2.50), gridspec_kw={"width_ratios": [1.18, 1.0, 1.02]})

    # (a) Matched-prefix 4-arm continuation direction control (L2)
    arm_specs = [
        ("supp_vext", -0.20, "o", "#2563EB", "Supp $v_{\\mathrm{ext}}$"),
        ("supp_rand_norm", 0.0, "D", "#64748B", "Rand (eq.-norm)"),
        ("supp_vtotal", 0.20, "^", "#D97706", "Supp $v_{\\mathrm{total}}$"),
    ]
    eb_models = [("4B-Base\n(n=12)", eb_base), ("4B-it\n(n=12)", eb_it)]
    for mi, (_, eb) in enumerate(eb_models):
        dv = eb["continuation_summary"]["deltas_vs_base"]
        for akey, off, mk, col, lbl in arm_specs:
            p = dv[akey]
            mu, lo, hi = p["mean"], p["ci_lo"], p["ci_hi"]
            axA.errorbar(
                [mu], [mi + off], xerr=[[mu - lo], [hi - mu]],
                fmt=mk, color=col, ecolor=col, capsize=2.4, elinewidth=1.15, ms=4.0,
                label=lbl if mi == 0 else None,
            )
    axA.axvline(0.0, color="black", lw=0.8, ls="--")
    axA.set_yticks([0, 1], [m[0] for m in eb_models], fontsize=6.9)
    axA.invert_yaxis()
    axA.set_ylim(1.88, -0.92)
    axA.set_xlim(-0.115, 0.055)
    axA.set_xticks([-0.10, -0.05, 0.00, 0.05])
    axA.tick_params(axis="x", labelsize=6.6)
    axA.set_xlabel("$\\Delta$ L2 Diversity vs. Base (95% CI)", fontsize=7.0)
    axA.set_title("(a) Matched-Prefix 4-Arm Control", fontsize=7.6, fontweight="bold")
    axA.text(0.50, 0.05, "Prop. 2(2): 0/576 viol. (max ratio 0.612)", transform=axA.transAxes,
             ha="center", va="bottom", fontsize=5.8, color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#94A3B8", lw=0.6))
    axA.legend(loc="upper center", fontsize=5.6, frameon=True, ncol=2, columnspacing=0.6, handletextpad=0.3)
    axA.grid(axis="x", ls="--", alpha=0.28)

    # (b) External English GSM8K core markers (N=30)
    g_models = [("qwen35_4b_base", "4B-Base"), ("qwen35_4b", "4B-it"), ("lfm25_24b_a2b", "LFM-24B")]
    y_g = np.arange(len(g_models), dtype=float)
    m_specs = [
        ("sp_ext", -0.18, "o", "#2166ac", "$\\rho_{\\mathrm{ext}}$"),
        ("sp_ext_partial_joint", 0.0, "s", "#b2182b", "Joint"),
        ("sp_total", 0.18, "^", "#D97706", "$\\rho_{\\mathrm{total}}$"),
    ]
    for mi, (mk, _) in enumerate(g_models):
        c = gsm["core"][mk]
        for skey, off, fmt, col, lbl in m_specs:
            p = c[skey]
            mu, lo, hi = p["mean"], p["ci_lo"], p["ci_hi"]
            axB.errorbar(
                [mu], [mi + off], xerr=[[mu - lo], [hi - mu]],
                fmt=fmt, color=col, ecolor=col, capsize=2.2, elinewidth=1.1, ms=3.8,
                label=lbl if mi == 0 else None,
            )
    axB.axvline(0.0, color="black", lw=0.8, ls="--")
    axB.set_yticks(y_g, [lbl for _, lbl in g_models], fontsize=6.9)
    axB.invert_yaxis()
    axB.set_xlim(-0.78, 0.72)
    axB.tick_params(axis="x", labelsize=6.6)
    axB.set_xlabel("GSM8K Spearman $\\rho$ (N=30)", fontsize=7.0)
    axB.set_title("(b) GSM8K External Markers", fontsize=7.6, fontweight="bold")
    axB.legend(loc="lower right", fontsize=5.9, frameon=True)
    axB.grid(axis="x", ls="--", alpha=0.28)

    # (c) External English GSM8K suppression deltas (L2 & L3, N=17-18)
    for mi, (mk, _) in enumerate(g_models):
        p2 = gsm["sample"][mk]["delta_supp_lo"]
        mu2, lo2, hi2 = p2["mean"], p2["ci_lo"], p2["ci_hi"]
        axC.errorbar(
            [mu2], [mi - 0.14], xerr=[[mu2 - lo2], [hi2 - mu2]],
            fmt="o", color="#2166ac", ecolor="#2166ac", capsize=2.3, elinewidth=1.1, ms=3.8,
            label="L2 Lexical" if mi == 0 else None,
        )
        p3 = ea2["gsm8k_l3"][mk]["delta_supp_lo"]
        mu3, lo3, hi3 = p3["mean"], p3["ci_lo"], p3["ci_hi"]
        axC.errorbar(
            [mu3], [mi + 0.14], xerr=[[mu3 - lo3], [hi3 - mu3]],
            fmt="s", color="#b2182b", ecolor="#b2182b", capsize=2.3, elinewidth=1.1, ms=3.6,
            label="L3 Semantic" if mi == 0 else None,
        )
    axC.axvline(0.0, color="black", lw=0.8, ls="--")
    axC.set_yticks(y_g, [f"{lbl}\n(n={gsm['sample'][mk]['n_valid']})" for mk, lbl in g_models], fontsize=6.6)
    axC.invert_yaxis()
    axC.set_ylim(2.45, -0.88)
    axC.set_xlim(-0.088, 0.075)
    axC.set_xticks([-0.05, 0.00, 0.05])
    axC.tick_params(axis="x", labelsize=6.6)
    axC.set_xlabel("$\\Delta$ Diversity (supp $-$ low, 95% CI)", fontsize=7.0)
    axC.set_title("(c) GSM8K Suppression Delta", fontsize=7.6, fontweight="bold")
    axC.legend(loc="upper center", fontsize=5.7, frameon=True, ncol=2, columnspacing=0.6, handletextpad=0.3)
    axC.grid(axis="x", ls="--", alpha=0.28)

    fig.tight_layout(w_pad=0.95)
    save_fig(fig, "fig7_direction_control_and_gsm8k")


def main() -> int:
    global FIG_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default=str(FIG_DIR), help="Directory for rendered PDF/PNG figures")
    args = ap.parse_args()
    out = Path(args.output_dir)
    FIG_DIR = out if out.is_absolute() else (ROOT / out).resolve()
    make_fig1_framework()
    make_fig2_theory_and_rebound()
    make_fig3_norm_control_and_exit()
    make_fig4_primary_and_heterogeneity()
    make_fig5_trajectory_and_calibration()
    make_fig6_intervention_audit()
    make_fig7_direction_control_and_gsm8k()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
