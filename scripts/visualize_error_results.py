"""Visualise error_analysis and error_sweep outputs.

Produces two figures:
  outputs/error_analysis/error_analysis_summary.png
  outputs/error_sweep/error_sweep_summary.png
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ERROR_ANALYSIS_DIR = Path("outputs/error_analysis")
ERROR_SWEEP_DIR    = Path("outputs/error_sweep")


# ---------------------------------------------------------------------------
# CSV loaders
# ---------------------------------------------------------------------------

def _load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return {}
    return {
        k: np.array([float(r[k]) if r[k] != "nan" else float("nan") for r in rows])
        for k in rows[0]
    }


def _load_sweep_csv(path: Path) -> dict[str, list]:
    with path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    result: dict[str, list] = {k: [] for k in rows[0]}
    for r in rows:
        for k, v in r.items():
            try:
                result[k].append(float(v))
            except ValueError:
                result[k].append(v)
    return result


# ---------------------------------------------------------------------------
# Figure 1: error_analysis
# ---------------------------------------------------------------------------

def plot_error_analysis(input_dir: Path) -> Path:
    d = _load_csv(input_dir / "per_run_metrics.csv")

    gt_io  = d["gt_identity_mean"]
    obs_io = d["obs_identity_mean"]
    gt_rc  = d["gt_corr_mean"]
    obs_rc = d["obs_corr_mean"]
    d_io   = d["delta_identity"]
    d_rc   = d["delta_corr"]
    missed   = d["n_missed"]
    fp       = d["n_fp"]
    switches = d["n_switches"]
    merges   = d.get("n_merges",   np.zeros(len(missed)))
    splits   = d.get("n_splits",   np.zeros(len(missed)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Error analysis: ground truth vs observed neighbour continuity", fontsize=12)

    BLUE   = "#4C72B0"
    ORANGE = "#DD8452"

    # [0,0] identity overlap — overlaid histograms
    ax = axes[0, 0]
    bins = np.linspace(0, 1, 25)
    ax.hist(gt_io,  bins=bins, alpha=0.6, color=BLUE,   label=f"GT    mean={np.nanmean(gt_io):.3f}")
    ax.hist(obs_io, bins=bins, alpha=0.6, color=ORANGE, label=f"Obs  mean={np.nanmean(obs_io):.3f}")
    ax.set_xlabel("Identity overlap (per-run mean)")
    ax.set_ylabel("Run count")
    ax.set_title("Identity overlap distribution")
    ax.legend(fontsize=9)

    # [0,1] rank correlation — overlaid histograms
    ax = axes[0, 1]
    bins_rc = np.linspace(-1, 1, 30)
    ax.hist(gt_rc,  bins=bins_rc, alpha=0.6, color=BLUE,   label=f"GT    mean={np.nanmean(gt_rc):.3f}")
    ax.hist(obs_rc, bins=bins_rc, alpha=0.6, color=ORANGE, label=f"Obs  mean={np.nanmean(obs_rc):.3f}")
    ax.set_xlabel("Rank correlation (per-run mean)")
    ax.set_ylabel("Run count")
    ax.set_title("Rank correlation distribution")
    ax.legend(fontsize=9)

    # [0,2] scatter: GT vs observed identity overlap
    ax = axes[0, 2]
    ax.scatter(gt_io, obs_io, s=10, alpha=0.4, color=BLUE, linewidths=0)
    lims = [0, 1]
    ax.plot(lims, lims, "k--", linewidth=0.8, label="no degradation")
    ax.set_xlabel("GT identity overlap")
    ax.set_ylabel("Observed identity overlap")
    ax.set_title("GT vs observed: identity overlap")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=9)

    # [1,0] scatter: GT vs observed rank correlation
    ax = axes[1, 0]
    valid = ~(np.isnan(gt_rc) | np.isnan(obs_rc))
    ax.scatter(gt_rc[valid], obs_rc[valid], s=10, alpha=0.4, color=ORANGE, linewidths=0)
    lims = [-1, 1]
    ax.plot(lims, lims, "k--", linewidth=0.8, label="no degradation")
    ax.set_xlabel("GT rank correlation")
    ax.set_ylabel("Observed rank correlation")
    ax.set_title("GT vs observed: rank correlation")
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    ax.legend(fontsize=9)

    # [1,1] error counts per run
    ax = axes[1, 1]
    all_counts = np.concatenate([missed, fp, switches, merges, splits])
    max_count  = int(np.nanmax(all_counts)) if len(all_counts) > 0 else 10
    bins_c = np.arange(0, max_count + 2) - 0.5
    ax.hist(missed,   bins=bins_c, alpha=0.6, color="#C44E52", label=f"Missed   mean={np.nanmean(missed):.1f}")
    ax.hist(fp,       bins=bins_c, alpha=0.6, color="#8172B2", label=f"FP       mean={np.nanmean(fp):.1f}")
    ax.hist(switches, bins=bins_c, alpha=0.6, color="#64B5CD", label=f"Switches mean={np.nanmean(switches):.1f}")
    if merges.any():
        ax.hist(merges, bins=bins_c, alpha=0.6, color="#DD8452", label=f"Merges   mean={np.nanmean(merges):.1f}")
    if splits.any():
        ax.hist(splits, bins=bins_c, alpha=0.6, color="#55A868", label=f"Splits   mean={np.nanmean(splits):.1f}")
    ax.set_xlabel("Error count per run")
    ax.set_ylabel("Run count")
    ax.set_title("Error counts per run")
    ax.legend(fontsize=9)

    # [1,2] delta identity vs delta rank correlation
    ax = axes[1, 2]
    valid = ~(np.isnan(d_io) | np.isnan(d_rc))
    ax.scatter(d_io[valid], d_rc[valid], s=10, alpha=0.4, color="#55A868", linewidths=0)
    ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.6, linestyle="--")
    ax.set_xlabel("Δ identity overlap")
    ax.set_ylabel("Δ rank correlation")
    ax.set_title("Per-run degradation")

    fig.tight_layout()
    out = input_dir / "error_analysis_summary.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: error_sweep
# ---------------------------------------------------------------------------

def plot_error_sweep(input_dir: Path) -> Path:
    s = _load_sweep_csv(input_dir / "sweep_summary.csv")

    conditions   = s["condition"]
    p_miss       = np.array(s["p_miss"],    dtype=float)
    lambda_fp    = np.array(s["lambda_fp"], dtype=float)
    p_switch     = np.array(s["p_switch"],  dtype=float)
    d_io         = np.array(s["delta_identity_mean"], dtype=float)
    d_rc         = np.array(s["delta_corr_mean"],     dtype=float)
    obs_io_mean  = np.array(s["obs_identity_mean"],   dtype=float)
    obs_io_std   = np.array(s["obs_identity_std"],    dtype=float)
    obs_rc_mean  = np.array(s["obs_corr_mean"],       dtype=float)
    obs_rc_std   = np.array(s["obs_corr_std"],        dtype=float)
    gt_io_mean   = np.array(s["gt_identity_mean"],    dtype=float)
    gt_rc_mean   = np.array(s["gt_corr_mean"],        dtype=float)

    # condition group masks
    miss_mask     = np.array([c.startswith("miss")    for c in conditions])
    fp_mask       = np.array([c.startswith("fp")      for c in conditions])
    switch_mask   = np.array([c.startswith("switch")  for c in conditions])
    combined_mask = np.array([c.startswith("all")     for c in conditions])
    baseline_mask = np.array([c == "baseline"         for c in conditions])

    BLUE   = "#4C72B0"
    ORANGE = "#DD8452"
    GREEN  = "#55A868"
    RED    = "#C44E52"

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle("Error sweep: degradation in neighbour continuity by error type", fontsize=12)

    baseline_io = float(gt_io_mean[baseline_mask][0])
    baseline_rc = float(gt_rc_mean[baseline_mask][0])

    def _sweep_panel(ax_io, ax_rc, mask, x_vals, xlabel, color):
        xs = x_vals[mask]
        order = np.argsort(xs)
        xs = xs[order]

        # identity overlap
        ax_io.plot(xs, obs_io_mean[mask][order], "o-", color=color, linewidth=1.8,
                   label="Observed")
        ax_io.fill_between(xs,
                           obs_io_mean[mask][order] - obs_io_std[mask][order],
                           obs_io_mean[mask][order] + obs_io_std[mask][order],
                           alpha=0.15, color=color)
        ax_io.axhline(baseline_io, color="gray", linewidth=1.0, linestyle="--",
                      label=f"GT baseline ({baseline_io:.3f})")
        ax_io.set_xlabel(xlabel)
        ax_io.set_ylabel("Identity overlap")
        ax_io.legend(fontsize=8)
        ax_io.set_ylim(0, 1.05)

        # rank correlation
        ax_rc.plot(xs, obs_rc_mean[mask][order], "s-", color=color, linewidth=1.8,
                   label="Observed")
        ax_rc.fill_between(xs,
                           obs_rc_mean[mask][order] - obs_rc_std[mask][order],
                           obs_rc_mean[mask][order] + obs_rc_std[mask][order],
                           alpha=0.15, color=color)
        ax_rc.axhline(baseline_rc, color="gray", linewidth=1.0, linestyle="--",
                      label=f"GT baseline ({baseline_rc:.3f})")
        ax_rc.set_xlabel(xlabel)
        ax_rc.set_ylabel("Rank correlation")
        ax_rc.legend(fontsize=8)
        ax_rc.set_ylim(-0.1, 1.05)

    # columns 0–2: individual sweeps
    axes[0, 0].set_title("Miss rate sweep")
    axes[1, 0].set_title("")
    _sweep_panel(axes[0, 0], axes[1, 0], miss_mask,   p_miss,    "p_miss",    BLUE)

    axes[0, 1].set_title("False positive sweep")
    _sweep_panel(axes[0, 1], axes[1, 1], fp_mask,     lambda_fp, "lambda_fp", ORANGE)

    axes[0, 2].set_title("ID switch sweep")
    _sweep_panel(axes[0, 2], axes[1, 2], switch_mask, p_switch,  "p_switch",  GREEN)

    # column 3: combined — grouped bar chart across all conditions
    all_mask    = ~baseline_mask
    cond_labels = [c for c, m in zip(conditions, all_mask) if m]
    d_io_all    = d_io[all_mask]
    d_rc_all    = d_rc[all_mask]

    x = np.arange(len(cond_labels))
    w = 0.38
    ax = axes[0, 3]
    ax.bar(x - w / 2, d_io_all, width=w, color=BLUE,   label="Δ identity",     alpha=0.85)
    ax.bar(x + w / 2, d_rc_all, width=w, color=ORANGE, label="Δ rank corr",    alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Degradation (Δ)")
    ax.set_title("All conditions: degradation")
    ax.legend(fontsize=8)

    # column 3 bottom: absolute observed values across all conditions
    ax = axes[1, 3]
    ax.bar(x - w / 2, obs_io_mean[all_mask], width=w, color=BLUE,   alpha=0.85,
           label="Obs identity")
    ax.bar(x + w / 2, obs_rc_mean[all_mask], width=w, color=ORANGE, alpha=0.85,
           label="Obs rank corr")
    ax.axhline(baseline_io, color=BLUE,   linewidth=1.0, linestyle="--", alpha=0.6)
    ax.axhline(baseline_rc, color=ORANGE, linewidth=1.0, linestyle="--", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Metric value")
    ax.set_title("All conditions: absolute values")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)

    fig.tight_layout()
    out = input_dir / "error_sweep_summary.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    out1 = plot_error_analysis(ERROR_ANALYSIS_DIR)
    print(f"Saved {out1}")

    out2 = plot_error_sweep(ERROR_SWEEP_DIR)
    print(f"Saved {out2}")


if __name__ == "__main__":
    main()
