"""Visualise aggregated neighbour continuity metrics from per_cell_metrics.csv."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INPUT_DIR = Path("outputs/neighbour_continuity")
OUTPUT_DIR = INPUT_DIR


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        header = f.readline().strip().split(",")
        has_weighted = "weighted_identity_overlap" in header
        data: dict[str, list] = {
            "run": [], "num_cells": [], "cell_id": [],
            "identity_overlap": [], "weighted_identity_overlap": [], "rank_correlation": [],
        }
        for line in f:
            parts = line.strip().split(",")
            if has_weighted:
                run, _, num_cells, cell_id, ov, wov, rc = parts
            else:
                run, _, num_cells, cell_id, ov, rc = parts
                wov = ov  # fall back to unweighted if column absent
            data["run"].append(int(run))
            data["num_cells"].append(int(num_cells))
            data["cell_id"].append(int(cell_id))
            data["identity_overlap"].append(float(ov))
            data["weighted_identity_overlap"].append(float(wov))
            data["rank_correlation"].append(float(rc) if rc != "nan" else float("nan"))
    return {k: np.array(v) for k, v in data.items()}


def main() -> None:
    csv_path = INPUT_DIR / "per_cell_metrics.csv"
    d = load_csv(csv_path)

    identity          = d["identity_overlap"]
    weighted_identity = d["weighted_identity_overlap"]
    correlation       = d["rank_correlation"]
    valid_corr        = correlation[~np.isnan(correlation)]
    num_cells_per_run = np.array(
        [d["num_cells"][d["run"] == r][0] for r in np.unique(d["run"])]
    )

    # per-run means (nanmean so border-excluded NaN cells are ignored)
    runs        = np.unique(d["run"])
    run_mean_io  = np.array([np.nanmean(identity[d["run"] == r])          for r in runs])
    run_mean_wio = np.array([np.nanmean(weighted_identity[d["run"] == r]) for r in runs])
    run_mean_rc  = np.array([np.nanmean(correlation[d["run"] == r])       for r in runs])

    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    fig.suptitle(
        f"Neighbour continuity  —  {len(runs)} runs  |  "
        f"256³ box  |  k=15  |  cells ~ N(100, 20)",
        fontsize=12,
    )

    valid_io  = identity[~np.isnan(identity)]
    valid_wio = weighted_identity[~np.isnan(weighted_identity)]

    # 1. Identity overlap distribution (interior cells only)
    ax = axes[0, 0]
    ax.hist(valid_io, bins=20, range=(0.0, 1.0), color="#4C72B0", edgecolor="white", linewidth=0.5)
    ax.axvline(np.nanmean(valid_io), color="crimson", linewidth=1.5,
               label=f"mean={np.nanmean(valid_io):.3f}  n={len(valid_io)}")
    ax.set_xlabel("Identity overlap")
    ax.set_ylabel("Cell count")
    ax.set_title("Identity overlap\n(interior cells, all runs)")
    ax.legend(fontsize=9)

    # 2. Weighted identity overlap distribution
    ax = axes[0, 1]
    ax.hist(valid_wio, bins=20, range=(0.0, 1.0), color="#8172B2",
            edgecolor="white", linewidth=0.5)
    ax.axvline(np.nanmean(valid_wio), color="crimson", linewidth=1.5,
               label=f"mean={np.nanmean(valid_wio):.3f}  n={len(valid_wio)}")
    ax.set_xlabel("Weighted identity overlap")
    ax.set_ylabel("Cell count")
    ax.set_title("Weighted identity overlap\n(inverse-distance weighted)")
    ax.legend(fontsize=9)

    # 3. Rank correlation distribution (valid cells)
    ax = axes[0, 2]
    ax.hist(valid_corr, bins=25, range=(-1.0, 1.0), color="#55A868", edgecolor="white", linewidth=0.5)
    ax.axvline(valid_corr.mean(), color="crimson", linewidth=1.5, label=f"mean={valid_corr.mean():.3f}")
    ax.set_xlabel("Rank correlation (Spearman ρ)")
    ax.set_ylabel("Cell count")
    ax.set_title("Rank correlation\n(cells with ≥2 shared neighbours)")
    ax.legend(fontsize=9)

    # 4. Identity overlap vs weighted identity overlap scatter
    ax = axes[1, 0]
    both_valid = ~np.isnan(identity) & ~np.isnan(weighted_identity)
    ax.scatter(identity[both_valid], weighted_identity[both_valid],
               s=6, alpha=0.3, color="#4C72B0", linewidths=0)
    lim = [0, 1]
    ax.plot(lim, lim, "k--", linewidth=0.8, label="equal")
    ax.set_xlabel("Identity overlap")
    ax.set_ylabel("Weighted identity overlap")
    ax.set_title("Unweighted vs weighted\n(interior cells)")
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=9)

    # 5. Identity overlap vs rank correlation scatter
    ax = axes[1, 1]
    valid_mask = ~np.isnan(identity) & ~np.isnan(correlation)
    ax.scatter(
        identity[valid_mask], correlation[valid_mask],
        s=6, alpha=0.3, color="#4C72B0", linewidths=0,
    )
    ax.set_xlabel("Identity overlap")
    ax.set_ylabel("Rank correlation (Spearman ρ)")
    ax.set_title("Identity vs rank correlation\n(per cell)")
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")

    # 6. Sampled num_cells distribution
    ax = axes[1, 2]
    bins = np.arange(num_cells_per_run.min() - 0.5, num_cells_per_run.max() + 1.5)
    ax.hist(num_cells_per_run, bins=bins, color="#C44E52", edgecolor="white", linewidth=0.5)
    ax.axvline(num_cells_per_run.mean(), color="black", linewidth=1.5,
               label=f"mean={num_cells_per_run.mean():.1f}")
    ax.set_xlabel("Num cells")
    ax.set_ylabel("Run count")
    ax.set_title("Sampled cell count\n(per run)")
    ax.legend(fontsize=9)

    # 7. Per-run mean identity overlap vs num_cells
    ax = axes[2, 0]
    xr = np.linspace(num_cells_per_run.min(), num_cells_per_run.max(), 100)
    ax.scatter(num_cells_per_run, run_mean_io,  s=40, alpha=0.8, color="#4C72B0", label="Unweighted")
    ax.scatter(num_cells_per_run, run_mean_wio, s=40, alpha=0.8, color="#8172B2", label="Weighted", marker="s")
    # polyfit only on runs where both metrics are valid
    fit_mask_io = ~np.isnan(run_mean_io)
    fit_mask_wio = ~np.isnan(run_mean_wio)
    if fit_mask_io.sum() >= 2:
        z = np.polyfit(num_cells_per_run[fit_mask_io], run_mean_io[fit_mask_io], 1)
        ax.plot(xr, np.polyval(z, xr), color="#4C72B0", linewidth=1.2, linestyle="--")
    if fit_mask_wio.sum() >= 2:
        zw = np.polyfit(num_cells_per_run[fit_mask_wio], run_mean_wio[fit_mask_wio], 1)
        ax.plot(xr, np.polyval(zw, xr), color="#8172B2", linewidth=1.2, linestyle="--")
    ax.set_xlabel("Num cells in run")
    ax.set_ylabel("Mean identity overlap")
    ax.set_title("Identity overlap vs density\n(per-run means)")
    ax.legend(fontsize=9)

    # 8. Per-run mean rank correlation vs num_cells
    ax = axes[2, 1]
    ax.scatter(num_cells_per_run, run_mean_rc, s=40, alpha=0.8, color="#55A868")
    fit_mask_rc = ~np.isnan(run_mean_rc)
    if fit_mask_rc.sum() >= 2:
        z2 = np.polyfit(num_cells_per_run[fit_mask_rc], run_mean_rc[fit_mask_rc], 1)
        ax.plot(xr, np.polyval(z2, xr), color="crimson", linewidth=1.2, linestyle="--")
    ax.set_xlabel("Num cells in run")
    ax.set_ylabel("Mean rank correlation")
    ax.set_title("Rank correlation vs density\n(per-run means)")

    # 9. Per-run weighted vs unweighted difference vs density
    ax = axes[2, 2]
    diff = run_mean_wio - run_mean_io
    ax.scatter(num_cells_per_run, diff, s=40, alpha=0.8, color="#DD8452")
    fit_mask_diff = ~np.isnan(diff)
    if fit_mask_diff.sum() >= 2:
        z3 = np.polyfit(num_cells_per_run[fit_mask_diff], diff[fit_mask_diff], 1)
        ax.plot(xr, np.polyval(z3, xr), color="crimson", linewidth=1.2, linestyle="--")
    ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")
    ax.set_xlabel("Num cells in run")
    ax.set_ylabel("Weighted − Unweighted identity")
    ax.set_title("Weighted vs unweighted difference\n(per-run means)")

    fig.tight_layout()
    out = OUTPUT_DIR / "neighbour_continuity_summary.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
