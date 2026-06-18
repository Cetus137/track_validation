"""Compute neighbour-continuity metrics on every consecutive frame pair in a
real tracking CSV and plot the time series for each metric.

Expected columns: track_id, t, x, y, z  (adjust COL_* constants if needed)

Usage:
    python scripts/run_real_data_metrics.py real_data/my_tracks.csv
    python scripts/run_real_data_metrics.py real_data/my_tracks.csv \\
        --output-dir outputs/my_run --sigma 15 --max-dist 75
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tracking_validation.metrics import compute_neighbour_continuity_observed

# ---------------------------------------------------------------------------
# CSV column names
COL_ID = "track_id"
COL_T  = "t"
COL_X  = "x"
COL_Y  = "y"
COL_Z  = "z"

BOX_MARGIN = 10.0   # padding added to data extent when inferring box size

METRIC_KEYS = [
    ("weighted_identity_overlap",            "WIO",           "#2166ac"),
    ("positional_weighted_identity_overlap", "PWIO",          "#6a3d9a"),
    ("rank_correlation",                     "RC",            "#b2182b"),
    ("penalised_rank_correlation",           "PRC",           "#d6604d"),
    ("track_survival",                       "Track survival","#1b7837"),
]
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute neighbour-continuity metrics on a real tracking CSV."
    )
    p.add_argument("input", type=Path,
                   help="Tracking CSV with columns: track_id, t, x, y, z")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Output directory (default: outputs/<stem>_metrics/)")
    p.add_argument("--k",           type=int,   default=7,
                   help="Neighbour count k for kNN mode (default: 7)")
    p.add_argument("--border-margin", type=float, default=0.0,
                   help="Border exclusion margin in µm (default: 0 — hull exclusion used in Delaunay mode)")
    p.add_argument("--max-dist",    type=float, default=75.0,
                   help="Max neighbour distance in µm (default: 75)")
    p.add_argument("--mode",        default="delaunay", choices=["delaunay", "knn"],
                   help="Neighbourhood mode (default: delaunay)")
    p.add_argument("--sigma",       type=float, default=5.0,
                   help="PWIO displacement sigma in µm (default: 5)")
    p.add_argument("--box-size",    type=float, nargs=3, metavar=("X", "Y", "Z"),
                   default=None,
                   help="Volume dimensions in µm (default: inferred from data + 10µm margin)")
    return p.parse_args()


def load_tracking_csv(path: Path) -> tuple[list[dict], pd.DataFrame]:
    df = pd.read_csv(path)
    missing = [c for c in (COL_ID, COL_T, COL_X, COL_Y, COL_Z) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}\nAvailable: {list(df.columns)}")
    frames = []
    for t in sorted(df[COL_T].unique()):
        sub = df[df[COL_T] == t].reset_index(drop=True)
        frames.append({
            "positions":    sub[[COL_X, COL_Y, COL_Z]].to_numpy(dtype=float),
            "assigned_ids": sub[COL_ID].to_numpy(dtype=int),
        })
    return frames, df


def _cfg_tag(cfg: argparse.Namespace) -> str:
    return (f"mode={cfg.mode}  border={cfg.border_margin}  "
            f"max_dist={cfg.max_dist}  sigma={cfg.sigma}")


def plot_timeseries(
    per_pair: dict[str, np.ndarray],
    n_pairs: int,
    cfg: argparse.Namespace,
    output_dir: Path,
) -> None:
    frame_pairs = np.arange(n_pairs)
    fig, axes = plt.subplots(len(METRIC_KEYS), 1,
                             figsize=(14, 3 * len(METRIC_KEYS)), sharex=True)
    fig.suptitle(
        f"Real data — neighbour-continuity metrics per frame pair\n"
        f"{_cfg_tag(cfg)}  ({n_pairs + 1} frames)",
        fontsize=10,
    )
    for ax, (key, label, color) in zip(axes, METRIC_KEYS):
        vals = per_pair[key]
        ax.plot(frame_pairs, vals, color=color, lw=1.2, alpha=0.8)
        ax.scatter(frame_pairs, vals, s=10, color=color, alpha=0.6, zorder=4)
        if len(vals) >= 5:
            kernel  = np.ones(5) / 5
            rolling = np.convolve(np.pad(vals.astype(float), 2, mode="edge"),
                                  kernel, mode="valid")
            ax.plot(frame_pairs, rolling, color=color, lw=2.2, alpha=0.35,
                    ls="--", label="5-pair rolling mean")
        overall = float(np.nanmean(vals))
        ax.axhline(overall, color=color, lw=1.0, ls=":", alpha=0.7,
                   label=f"mean = {overall:.4f}")
        ax.set_ylabel(label, fontsize=9)
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)
    for ax in axes:
        for band_start in range(0, n_pairs, 20):
            ax.axvspan(band_start, min(band_start + 10, n_pairs),
                       color="grey", alpha=0.04)
    axes[-1].set_xlabel("Frame pair index  (t → t+1)", fontsize=9)
    fig.tight_layout()
    path = output_dir / "metrics_timeseries.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved time-series plot  → {path}")


def plot_summary_strip(
    per_pair: dict[str, np.ndarray],
    n_pairs: int,
    cfg: argparse.Namespace,
    output_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle(
        f"Neighbour-continuity metrics — mean ± std across {n_pairs} frame pairs\n"
        f"{_cfg_tag(cfg)}",
        fontsize=10,
    )
    rng = np.random.default_rng(42)
    for xi, (key, _, color) in enumerate(METRIC_KEYS):
        vals = per_pair[key]
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(xi + jitter, vals, s=14, color=color, alpha=0.4, zorder=3)
        m, s = float(np.nanmean(vals)), float(np.nanstd(vals))
        ax.errorbar(xi, m, yerr=s, fmt="o", color="black",
                    markersize=7, capsize=8, capthick=2, elinewidth=2, zorder=5)
        ax.text(xi, m + s + 0.003, f"{m:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(np.arange(len(METRIC_KEYS)))
    ax.set_xticklabels([label for _, label, _ in METRIC_KEYS], fontsize=10)
    ax.set_ylabel("Score", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "metrics_summary.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved summary strip     → {path}")


def plot_vs_z(
    metrics: dict,
    df: pd.DataFrame,
    cfg: argparse.Namespace,
    output_dir: Path,
    n_bins: int = 20,
) -> None:
    cell_ids  = metrics["cell_ids"]
    mean_z    = df.groupby(COL_ID)[COL_Z].mean()
    z_aligned = pd.Series(cell_ids).map(mean_z).to_numpy(dtype=float)
    valid     = np.isfinite(z_aligned)
    z_vals    = z_aligned[valid]
    z_edges   = np.linspace(z_vals.min(), z_vals.max(), n_bins + 1)
    z_centres = 0.5 * (z_edges[:-1] + z_edges[1:])

    plot_metrics = [(k, l, c) for k, l, c in METRIC_KEYS
                    if k in ("weighted_identity_overlap",
                             "positional_weighted_identity_overlap",
                             "rank_correlation",
                             "penalised_rank_correlation")]

    fig, axes = plt.subplots(1, len(plot_metrics),
                             figsize=(5 * len(plot_metrics), 5), sharey=False)
    fig.suptitle(
        f"Metrics vs mean track z  —  {cfg.input.name}\n"
        f"mode={cfg.mode}  max_dist={cfg.max_dist}  n_bins={n_bins}",
        fontsize=10,
    )
    for ax, (key, label, color) in zip(axes, plot_metrics):
        per_cell = np.nanmean(metrics[key], axis=0)[valid]
        if len(z_vals) > 5000:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(z_vals), size=5000, replace=False)
            ax.scatter(z_vals[idx], per_cell[idx], s=4, alpha=0.2, color=color, linewidths=0)
        else:
            ax.scatter(z_vals, per_cell, s=4, alpha=0.25, color=color, linewidths=0)

        bin_means = np.full(n_bins, np.nan)
        bin_stds  = np.full(n_bins, np.nan)
        for bi in range(n_bins):
            mask = (z_vals >= z_edges[bi]) & (z_vals < z_edges[bi + 1])
            if mask.sum() >= 3:
                bin_means[bi] = np.nanmean(per_cell[mask])
                bin_stds[bi]  = np.nanstd(per_cell[mask])

        ok = np.isfinite(bin_means)
        ax.plot(z_centres[ok], bin_means[ok], color=color, lw=2.0, zorder=5,
                label="bin mean")
        ax.fill_between(z_centres[ok],
                        bin_means[ok] - bin_stds[ok],
                        bin_means[ok] + bin_stds[ok],
                        color=color, alpha=0.2, zorder=4, label="±1 std")
        overall = float(np.nanmean(per_cell))
        ax.axhline(overall, color=color, lw=1.0, ls=":", alpha=0.7,
                   label=f"mean = {overall:.4f}")
        ax.set_xlabel("Mean z of track (voxels)", fontsize=9)
        ax.set_ylabel(label, fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    path = output_dir / "metrics_vs_z.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved z-profile plot    → {path}")


def main() -> None:
    cfg = parse_args()

    output_dir = cfg.output_dir or Path("outputs") / f"{cfg.input.stem}_metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {cfg.input} ...")
    frames, df = load_tracking_csv(cfg.input)
    n_frames   = len(frames)
    n_pairs    = n_frames - 1
    mean_cells = np.mean([len(f["assigned_ids"]) for f in frames])
    print(f"  {n_frames} timepoints  ({n_pairs} frame pairs)  "
          f"mean {mean_cells:.0f} cells/frame")

    if cfg.box_size is not None:
        box_size = tuple(cfg.box_size)
    else:
        box_size = (
            float(df[COL_X].max() + BOX_MARGIN),
            float(df[COL_Y].max() + BOX_MARGIN),
            float(df[COL_Z].max() + BOX_MARGIN),
        )
        print(f"  Box inferred from data: {box_size[0]:.1f} × {box_size[1]:.1f} × {box_size[2]:.1f}")

    print(f"Computing metrics  {_cfg_tag(cfg)}  k={cfg.k} ...")
    metrics = compute_neighbour_continuity_observed(
        frames,
        k=cfg.k,
        box_size=box_size,
        border_margin=cfg.border_margin,
        max_neighbour_distance=cfg.max_dist,
        neighbourhood_mode=cfg.mode,
        displacement_sigma=cfg.sigma,
    )

    # per-pair means
    per_pair: dict[str, np.ndarray] = {}
    for key, _, _ in METRIC_KEYS:
        arr = metrics[key]
        per_pair[key] = np.nanmean(arr, axis=1) if arr.ndim == 2 else arr.astype(float)

    n_valid = np.sum(~np.isnan(metrics["weighted_identity_overlap"]), axis=1).astype(float)

    # --- per-pair CSV ---------------------------------------------------------
    csv_path = output_dir / "per_pair_metrics.csv"
    with csv_path.open("w") as f:
        f.write("frame_pair,t0,t1," + ",".join(k for k, _, _ in METRIC_KEYS) + ",n_valid_cells\n")
        for i in range(n_pairs):
            vals = ",".join(f"{per_pair[k][i]:.6f}" for k, _, _ in METRIC_KEYS)
            f.write(f"{i},{i},{i+1},{vals},{int(n_valid[i])}\n")
    print(f"Saved per-pair CSV      → {csv_path}")

    # --- summary JSON ---------------------------------------------------------
    def _stats(arr: np.ndarray) -> dict:
        return {"mean": float(np.nanmean(arr)), "std": float(np.nanstd(arr)),
                "min":  float(np.nanmin(arr)),  "max": float(np.nanmax(arr))}

    summary: dict = {
        "source":               str(cfg.input),
        "n_frames":             n_frames,
        "n_pairs":              n_pairs,
        "neighbourhood_mode":   cfg.mode,
        "k_neighbours":         cfg.k,
        "border_margin":        cfg.border_margin,
        "max_neighbour_distance": cfg.max_dist,
        "displacement_sigma":   cfg.sigma,
        "box_size":             list(box_size),
    }
    for key, _, _ in METRIC_KEYS:
        summary[key] = _stats(per_pair[key])
    with (output_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    # --- plots ----------------------------------------------------------------
    plot_timeseries(per_pair, n_pairs, cfg, output_dir)
    plot_summary_strip(per_pair, n_pairs, cfg, output_dir)
    plot_vs_z(metrics, df, cfg, output_dir)

    # --- console summary ------------------------------------------------------
    print()
    print(f"  {'Metric':<45}  {'Mean':>7}  {'Std':>6}")
    print(f"  {'-'*45}  {'-'*7}  {'-'*6}")
    for key, label, _ in METRIC_KEYS:
        v = per_pair[key]
        print(f"  {label:<45}  {np.nanmean(v):>7.4f}  {np.nanstd(v):>6.4f}")
    print()
    print(f"All outputs saved to {output_dir}/")


if __name__ == "__main__":
    main()
