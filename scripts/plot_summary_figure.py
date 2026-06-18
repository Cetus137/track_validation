"""Summary figure: diagnostic signatures of the three neighbourhood continuity metrics.

Three panels (one per error type) show how WIO, RC, and track survival respond
to independently varied error rates on real tissue tracking data.  Metric values
are normalised by the error-free baseline so all curves start at 1.0.

Output: outputs/summary_figure.{png,pdf}
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── style ─────────────────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family":        "sans-serif",
    "font.size":          8,
    "axes.linewidth":     0.8,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "xtick.major.size":   3,
    "ytick.major.size":   3,
    "xtick.major.width":  0.8,
    "ytick.major.width":  0.8,
    "lines.linewidth":    1.6,
    "lines.markersize":   4,
})

# ── data ──────────────────────────────────────────────────────────────────────
CSV = Path("outputs/node3_eq_weights_theta5_de1_tracks_sweep/sweep_results.csv")
df  = pd.read_csv(CSV)
bl  = df[df["sweep_lever"] == "baseline"].iloc[0]

METRICS = {
    "weighted_identity_overlap":             ("WIO",           "#2166ac", "-",  "o"),
    "positional_weighted_identity_overlap":  ("PWIO",          "#6a3d9a", "-.", "D"),
    "rank_correlation":                      ("RC",            "#b2182b", "--", "s"),
    "penalised_rank_correlation":            ("PRC",           "#d6604d", "--", "P"),
    "track_survival":                        ("Track survival","#1b7837", ":",  "^"),
}

PANELS = [
    ("p_miss",   "p_miss",   "Missed detection rate, $p_{\\mathrm{miss}}$ (%)"),
    ("p_fp",     "p_fp",     "False positive rate, $p_{\\mathrm{fp}}$ (%)"),
    ("p_switch", "p_switch", "ID switch rate, $p_{\\mathrm{sw}}$ (%)"),
]

PANEL_LABELS = "ABC"

# ── figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8), sharey=True)
fig.subplots_adjust(wspace=0.08, left=0.09, right=0.98, top=0.85, bottom=0.20)

for ax, (lever, x_col, xlabel), panel_label in zip(axes, PANELS, PANEL_LABELS):
    sub = df[df["sweep_lever"] == lever].sort_values(x_col)

    # grey baseline reference
    ax.axhline(1.0, color="#aaaaaa", linewidth=0.7, linestyle="-", zorder=0)

    for key, (label, color, ls, marker) in METRICS.items():
        x = sub[x_col].values * 100          # → percentage
        y = sub[key].values / float(bl[key]) # normalise to baseline
        ax.plot(x, y, color=color, linestyle=ls, marker=marker,
                label=label, clip_on=False)

    ax.set_xlabel(xlabel, fontsize=7.5)
    ax.set_xlim(-0.8, 27)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xticklabels(["0", "5", "10", "15", "20", "25"], fontsize=7)

    # panel letter
    ax.text(-0.18, 1.06, panel_label, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top")

# shared y-axis
axes[0].set_ylabel("Normalised metric value", fontsize=8)
axes[0].set_ylim(0.30, 1.08)
axes[0].set_yticks([0.4, 0.6, 0.8, 1.0])
axes[0].set_yticklabels(["0.4", "0.6", "0.8", "1.0"], fontsize=7)

# legend — single shared legend above centre panel
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels,
           loc="upper center", ncol=5, frameon=False,
           fontsize=7.5, bbox_to_anchor=(0.53, 1.01),
           handlelength=2.0, columnspacing=1.0)

# ── save ──────────────────────────────────────────────────────────────────────
out = Path("outputs")
out.mkdir(exist_ok=True)
fig.savefig(out / "summary_figure.png", dpi=300, bbox_inches="tight")
fig.savefig(out / "summary_figure.pdf",           bbox_inches="tight")
print("Saved → outputs/summary_figure.{png,pdf}")
