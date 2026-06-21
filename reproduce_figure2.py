"""
reproduce_figure2.py
====================

Reproduces Figure 2 of the manuscript (4-panel sensitivity-weighted
two-panel plasma-protein triage cascade) from raw NPX values using
fixed coefficients in cadasil_gates.py.

Usage
-----
    python reproduce_figure2.py --npx Olink_CADASIL_NPX.xlsx \
                                --sheet Sheet1 \
                                --out_dir figures/

The input file must be an Olink NPX matrix in long-form-by-sample (rows =
samples, columns = proteins + a 'Group' column).

Required protein columns:
    SIRT2, CCL4, CST5, IL33, FGF-21,           # Gate A
    CXCL1, IL-10RA, STAMBP, CCL3, CCL11        # Gate B

Required metadata column:
    Group  ∈ {'CADASIL', 'Healthy', 'Stroke'}
"""

from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

from cadasil_gates import (
    run_cascade, screening_performance,
    THRESHOLD_A, THRESHOLD_B
)


# ---------- Style constants (manuscript-consistent) -------------------------
COLOR_GATE_A = "#27AE60"
COLOR_GATE_B = "#2980B9"
COLOR_TIER   = {"HIGH": "#E57373", "INTERMEDIATE": "#F4D35E", "LOW": "#81C784"}
TIER_ORDER   = ["HIGH", "INTERMEDIATE", "LOW"]
GROUP_ORDER  = ["Healthy", "Stroke", "CADASIL"]


# ---------- Panel B: ROC curves ---------------------------------------------
def plot_panel_b(ax, df, result):
    """ROC curves for Gate A (vs Healthy) and Gate B (vs Stroke)."""
    # Gate A: CADASIL vs Healthy
    mask_a = df["Group"].isin(["CADASIL", "Healthy"])
    y_a = (df.loc[mask_a, "Group"] == "CADASIL").astype(int).values
    p_a = result.p_a[mask_a.values]
    fpr_a, tpr_a, _ = roc_curve(y_a, p_a)
    auc_a = roc_auc_score(y_a, p_a)

    # Gate B: CADASIL vs Stroke
    mask_b = df["Group"].isin(["CADASIL", "Stroke"])
    y_b = (df.loc[mask_b, "Group"] == "CADASIL").astype(int).values
    p_b = result.p_b[mask_b.values]
    fpr_b, tpr_b, _ = roc_curve(y_b, p_b)
    auc_b = roc_auc_score(y_b, p_b)

    ax.plot(fpr_a, tpr_a, color=COLOR_GATE_A, lw=2,
            label=f"Gate A (vs Healthy)\nAUC = {auc_a:.2f}")
    ax.plot(fpr_b, tpr_b, color=COLOR_GATE_B, lw=2, ls="--",
            label=f"Gate B (vs Stroke)\nAUC = {auc_b:.2f}")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, ls=":")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_aspect("equal"); ax.legend(loc="lower right", fontsize=10,
                                     frameon=True, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.35)
    return {"auc_a": auc_a, "auc_b": auc_b}


# ---------- Panel C: Risk-tier composition stacked bar ----------------------
def plot_panel_c(ax, df, result):
    """Stacked horizontal bars: tier counts per group."""
    tier_arr = result.tier
    composition = {}
    for grp in GROUP_ORDER:
        idx = df["Group"].values == grp
        ts = tier_arr[idx]
        composition[grp] = {t: int((ts == t).sum()) for t in TIER_ORDER}

    y_pos = np.arange(len(GROUP_ORDER))[::-1]
    cum = np.zeros(len(GROUP_ORDER))
    for tier in TIER_ORDER:
        widths = [composition[g][tier] for g in GROUP_ORDER]
        bars = ax.barh(y_pos, widths, left=cum, color=COLOR_TIER[tier],
                       edgecolor="white", label=tier.title(),
                       hatch={"HIGH":"//","INTERMEDIATE":"\\\\","LOW":".."}[tier])
        for ypos, w, c in zip(y_pos, widths, cum):
            if w > 0:
                ax.text(c + w/2, ypos, str(w), ha="center", va="center",
                        fontsize=11, fontweight="bold")
        cum += np.array(widths)

    ax.set_yticks(y_pos); ax.set_yticklabels(GROUP_ORDER)
    ax.set_xlabel("Number of subjects")
    ax.legend(loc="lower right", fontsize=9, frameon=True, framealpha=0.9)
    ax.set_xlim(0, max(cum) * 1.05)
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)
    return composition


# ---------- Panel D: Screening performance table ----------------------------
def plot_panel_d(ax, df, result, auc_a, auc_b):
    """Display CV-AUC and screening performance metrics."""
    y_cad = (df["Group"].values == "CADASIL").astype(int)
    perf_refer = screening_performance(result.tier, y_cad, screen="refer")
    perf_high  = screening_performance(result.tier, y_cad, screen="high")

    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.axis("off")

    # Apparent AUC subtable
    ax.text(0.5, 8.4, "Panel",         fontsize=11, fontweight="bold")
    ax.text(6.0, 8.4, "Apparent AUC",  fontsize=11, fontweight="bold")
    ax.plot([0.4, 9.6], [8.15, 8.15], color="lightgray", lw=0.8)
    ax.text(0.5, 7.55, "Gate A (vs Healthy)", fontsize=11)
    ax.text(6.0, 7.55, f"{auc_a:.3f}",        fontsize=11)
    ax.text(0.5, 6.95, "Gate B (vs Stroke)",  fontsize=11)
    ax.text(6.0, 6.95, f"{auc_b:.3f}",        fontsize=11)

    # Operating point subtable
    ax.text(0.5, 5.7, "Screen",      fontsize=11, fontweight="bold")
    ax.text(5.0, 5.7, "Sens / NPV",  fontsize=11, fontweight="bold")
    ax.text(7.7, 5.7, "Spec / PPV",  fontsize=11, fontweight="bold")
    ax.plot([0.4, 9.6], [5.45, 5.45], color="lightgray", lw=0.8)
    ax.text(0.5, 4.85, "Refer (HIGH+INT)", fontsize=11)
    ax.text(5.0, 4.85, f"{perf_refer['sensitivity']:.2f} / {perf_refer['NPV']:.2f}", fontsize=11)
    ax.text(7.7, 4.85, f"{perf_refer['specificity']:.2f} / {perf_refer['PPV']:.2f}", fontsize=11)
    ax.text(0.5, 4.25, "HIGH tier only", fontsize=11)
    ax.text(5.0, 4.25, f"{perf_high['sensitivity']:.2f} / {perf_high['NPV']:.2f}", fontsize=11)
    ax.text(7.7, 4.25, f"{perf_high['specificity']:.2f} / {perf_high['PPV']:.2f}", fontsize=11)

    # Footnote
    ax.text(0.5, 3.0,
            "Apparent AUCs are reported here for in-sample reproduction;\n"
            "cross-validated AUCs (Gate A 0.87 ± 0.02; Gate B 0.86 ± 0.03)\n"
            "shown in the published manuscript use 5-fold × 50 repeats CV.",
            fontsize=8.5, color="dimgray", style="italic")

    return {"refer": perf_refer, "high_only": perf_high}


# ---------- Panel A: Decision tree (schematic) ------------------------------
def plot_panel_a(ax):
    """Schematic of the two-gate decision algorithm (matches Figure 2A)."""
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    def box(x, y, w, h, label, color, fontsize=9):
        rect = plt.Rectangle((x - w/2, y - h/2), w, h, facecolor=color,
                             edgecolor="black", linewidth=1)
        ax.add_patch(rect)
        ax.text(x, y, label, ha="center", va="center", fontsize=fontsize)

    # Gate A node
    box(5.0, 8.8, 4.4, 1.1,
        "GATE A\nCADASIL vs Healthy\n(CCL4, CST5, IL33, SIRT2, FGF-21)",
        "#BDDFF5")

    # Gate B nodes (×2)
    box(2.5, 6.3, 4.0, 1.1,
        "GATE B\nCADASIL vs Stroke\n(IL-10RA, STAMBP, CXCL1, CCL11, CCL3)",
        "#FAD8B3")
    box(7.5, 6.3, 4.0, 1.1,
        "GATE B\nCADASIL vs Stroke\n(IL-10RA, STAMBP, CXCL1, CCL11, CCL3)",
        "#FAD8B3")

    # Risk tier leaves
    box(1.2, 3.7, 2.0, 0.9, "HIGH",         COLOR_TIER["HIGH"],       11)
    box(3.7, 3.7, 2.0, 0.9, "INTERMEDIATE", COLOR_TIER["INTERMEDIATE"], 11)
    box(6.3, 3.7, 2.0, 0.9, "INTERMEDIATE", COLOR_TIER["INTERMEDIATE"], 11)
    box(8.8, 3.7, 2.0, 0.9, "LOW",          COLOR_TIER["LOW"],        11)

    # Action boxes
    box(3.5, 1.5, 5.4, 0.8, "NOTCH3 genetic test", "#1F3A93", 11)
    ax.texts[-1].set_color("white")
    box(8.8, 1.5, 2.2, 0.8, "Routine F/U", "#1F3A93", 11)
    ax.texts[-1].set_color("white")

    # Arrows / annotations
    ax.annotate("", xy=(2.5, 7.0), xytext=(4.2, 8.2),
                arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.annotate("", xy=(7.5, 7.0), xytext=(5.8, 8.2),
                arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.text(3.0, 7.7, f"$P_A \\geq {THRESHOLD_A}$", fontsize=9)
    ax.text(6.0, 7.7, f"$P_A < {THRESHOLD_A}$",     fontsize=9)

    for x_src, x_pos_label, x_neg_label in [(2.5, 1.2, 3.7), (7.5, 6.3, 8.8)]:
        ax.annotate("", xy=(x_pos_label, 4.4), xytext=(x_src - 0.5, 5.7),
                    arrowprops=dict(arrowstyle="->", lw=1.0))
        ax.annotate("", xy=(x_neg_label, 4.4), xytext=(x_src + 0.5, 5.7),
                    arrowprops=dict(arrowstyle="->", lw=1.0))

    ax.annotate("", xy=(3.5, 2.0), xytext=(1.2, 3.2),
                arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.annotate("", xy=(3.5, 2.0), xytext=(3.7, 3.2),
                arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.annotate("", xy=(3.5, 2.0), xytext=(6.3, 3.2),
                arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.annotate("", xy=(8.8, 2.0), xytext=(8.8, 3.2),
                arrowprops=dict(arrowstyle="->", lw=1.0))


# ---------- Main ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Reproduce manuscript Figure 2.")
    parser.add_argument("--npx",     required=True, help="Path to NPX Excel file.")
    parser.add_argument("--sheet",   default="Sheet1", help="Sheet name (default: Sheet1).")
    parser.add_argument("--out_dir", default="figures", help="Output directory.")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading {args.npx} (sheet '{args.sheet}') ...")
    df = pd.read_excel(args.npx, sheet_name=args.sheet)
    if "Group" not in df.columns:
        raise ValueError("Input must contain a 'Group' column.")
    print(f"  Cohort: {dict(df['Group'].value_counts())}, total n = {len(df)}")

    # Run cascade
    result = run_cascade(df)

    # Print summary to stdout
    y_cad = (df["Group"].values == "CADASIL").astype(int)
    print("\n--- Risk-tier composition ---")
    for g in GROUP_ORDER:
        idx = df["Group"].values == g
        n_h = int((result.tier[idx] == "HIGH").sum())
        n_i = int((result.tier[idx] == "INTERMEDIATE").sum())
        n_l = int((result.tier[idx] == "LOW").sum())
        print(f"  {g:8s}  HIGH={n_h:>2}  INT={n_i:>2}  LOW={n_l:>2}")
    print("\n--- Screening performance ---")
    for screen in ["refer", "high"]:
        p = screening_performance(result.tier, y_cad, screen=screen)
        print(f"  {screen:5s}  Sens={p['sensitivity']:.2f}  Spec={p['specificity']:.2f}"
              f"  PPV={p['PPV']:.2f}  NPV={p['NPV']:.2f}  "
              f"(TP={p['TP']} FN={p['FN']} TN={p['TN']} FP={p['FP']})")

    # Save per-sample output
    out_csv = os.path.join(args.out_dir, "per_sample_scores.csv")
    out = result.to_dataframe()
    out.insert(0, "Group", df["Group"].values)
    out.to_csv(out_csv, index=False)
    print(f"\nPer-sample scores saved to {out_csv}")

    # Render Figure 2 (4 panels)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
                         "axes.linewidth":1.0, "axes.edgecolor":"black"})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    plot_panel_a(axes[0, 0]); axes[0, 0].set_title("(A) Decision algorithm",
                                                   fontsize=13, fontweight="bold", loc="left")
    aucs = plot_panel_b(axes[0, 1], df, result)
    axes[0, 1].set_title("(B) ROC curves",   fontsize=13, fontweight="bold", loc="left")
    plot_panel_c(axes[1, 0], df, result)
    axes[1, 0].set_title("(C) Risk-tier composition by group",
                         fontsize=13, fontweight="bold", loc="left")
    plot_panel_d(axes[1, 1], df, result, aucs["auc_a"], aucs["auc_b"])
    axes[1, 1].set_title("(D) Screening performance",
                         fontsize=13, fontweight="bold", loc="left")
    plt.tight_layout()
    out_png = os.path.join(args.out_dir, "Figure2_reproduced.png")
    out_tif = os.path.join(args.out_dir, "Figure2_reproduced.tif")
    plt.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.savefig(out_tif, dpi=300, bbox_inches="tight", facecolor="white",
                pil_kwargs={"compression":"tiff_lzw"})
    plt.close()
    print(f"Figure 2 saved to {out_png} and {out_tif}")


if __name__ == "__main__":
    main()
