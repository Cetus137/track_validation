"""Compare two tracking runs on the same data using neighbour continuity metrics.

Loads two CSV tracking results (no ground truth required), converts each to the
observed_frames format, then computes and plots identity overlap, weighted
identity overlap, and rank correlation across all consecutive frame pairs.

Expected CSV format (column names are configurable below):
    track_id, t, x, y, z
    1, 0, 12.3, 45.6, 78.9
    1, 1, 12.5, 45.8, 79.1
    ...

Usage:
    Edit TRACKING_A, TRACKING_B, and the column-name constants below,
    then run:  python scripts/compare_tracking_runs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tracking_validation.metrics import compute_neighbour_continuity_observed

# ---------------------------------------------------------------------------
# --- Edit these paths and settings ------------------------------------------
# ---------------------------------------------------------------------------
TRACKING_A   = Path("data/tracking_A.csv")   # first tracker output
TRACKING_B   = Path("data/tracking_B.csv")   # second tracker output
LABEL_A      = "Tracker A"
LABEL_B      = "Tracker B"

K_NEIGHBOURS            = 10
BORDER_MARGIN           = 0.0    # exclude cells within this distance of any face (0 = disabled)
MAX_NEIGHBOUR_DISTANCE  = None   # hard distance cutoff for neighbourhood membership (None = use all k)
BOX_SIZE                = None   # set to (Lx, Ly, Lz) when BORDER_MARGIN > 0
OUTPUT_DIR    = Path("outputs/tracking_comparison")

# CSV column names (adjust to match your files)
COL_ID = "track_id"
COL_T  = "t"
COL_X  = "x"
COL_Y  = "y"
COL_Z  = "z"
# ---------------------------------------------------------------------------


def load_tracking_csv(path: Path) -> list[dict]:
    """Load a tracking CSV into the observed_frames list format.

    Returns a list of T dicts, each with:
        positions    (N, 3)  float64
        assigned_ids (N,)    int64
    sorted by ascending timepoint.
    """
    df = pd.read_csv(path)
    missing = [c for c in (COL_ID, COL_T, COL_X, COL_Y, COL_Z) if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path}: missing columns {missing}.\n"
            f"Available columns: {list(df.columns)}\n"
            f"Edit the COL_* constants at the top of this script."
        )

    frames = []
    for t in sorted(df[COL_T].unique()):
        sub = df[df[COL_T] == t].reset_index(drop=True)
        frames.append({
            "positions":    sub[[COL_X, COL_Y, COL_Z]].to_numpy(dtype=float),
            "assigned_ids": sub[COL_ID].to_numpy(dtype=int),
        })
    return frames


def _per_frame_means(metrics: dict) -> dict[str, np.ndarray]:
    """Collapse (T-1, n_ids) arrays to per-frame nanmean."""
    return {
        "identity":          np.nanmean(metrics["identity_overlap"],          axis=1),
        "weighted_identity": np.nanmean(metrics["weighted_identity_overlap"], axis=1),
        "rank_correlation":  np.nanmean(metrics["rank_correlation"],          axis=1),
        "cell_count":        np.array([
            np.sum(~np.isnan(metrics["identity_overlap"][ti]))
            for ti in range(metrics["identity_overlap"].shape[0])
        ]),
    }


def _summarise(values: np.ndarray, label: str) -> dict:
    valid = values[~np.isnan(values)]
    return {
        "label":   label,
        "mean":    float(np.nanmean(valid)),
        "std":     float(np.nanstd(valid)),
        "min":     float(np.nanmin(valid)),
        "max":     float(np.nanmax(valid)),
        "n_pairs": int(len(valid)),
    }


def plot_comparison(
    means_a: dict,
    means_b: dict,
    n_frames: int,
    output_path: Path,
) -> None:
    frame_pairs = np.arange(n_frames - 1)
    metrics = [
        ("identity",          "Identity overlap",          0.0, 1.0),
        ("weighted_identity", "Weighted identity overlap", 0.0, 1.0),
        ("rank_correlation",  "Rank correlation",         -1.0, 1.0),
        ("cell_count",        "Cells tracked per pair",    None, None),
    ]

    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 3 * len(metrics)), sharex=True)
    fig.suptitle(
        f"Tracking comparison — k={K_NEIGHBOURS} neighbours\n"
        f"{LABEL_A}  vs  {LABEL_B}",
        fontsize=12,
    )

    colors = {"A": "#2196F3", "B": "#F44336"}

    for ax, (key, title, ymin, ymax) in zip(axes, metrics):
        va = means_a[key]
        vb = means_b[key]

        ax.plot(frame_pairs, va, color=colors["A"], lw=1.5, label=LABEL_A, alpha=0.9)
        ax.plot(frame_pairs, vb, color=colors["B"], lw=1.5, label=LABEL_B, alpha=0.9)

        if key != "cell_count":
            # shade the difference
            ax.fill_between(frame_pairs, va, vb,
                            where=(va >= vb), alpha=0.15, color=colors["A"],
                            label=f"{LABEL_A} better")
            ax.fill_between(frame_pairs, va, vb,
                            where=(vb > va),  alpha=0.15, color=colors["B"],
                            label=f"{LABEL_B} better")

        ax.set_ylabel(title, fontsize=9)
        if ymin is not None:
            ax.set_ylim(ymin, ymax)
        ax.axhline(0, color="grey", lw=0.5, ls="--")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Frame pair index", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison plot → {output_path}")


def plot_metric_scatter(
    means_a: dict,
    means_b: dict,
    output_path: Path,
) -> None:
    """Scatter: identity overlap vs rank correlation, one point per frame pair."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f"Metric space — {LABEL_A} vs {LABEL_B}", fontsize=11)

    for ax, (xa, ya, xb, yb, xlabel, ylabel) in zip(axes, [
        (means_a["identity"], means_a["rank_correlation"],
         means_b["identity"], means_b["rank_correlation"],
         "Identity overlap", "Rank correlation"),
        (means_a["identity"], means_a["weighted_identity"],
         means_b["identity"], means_b["weighted_identity"],
         "Identity overlap", "Weighted identity overlap"),
    ]):
        ax.scatter(xa, ya, s=15, alpha=0.6, label=LABEL_A, color="#2196F3")
        ax.scatter(xb, yb, s=15, alpha=0.6, label=LABEL_B, color="#F44336")
        # means
        ax.scatter([np.nanmean(xa)], [np.nanmean(ya)], s=80, marker="*",
                   color="#2196F3", edgecolors="black", zorder=5)
        ax.scatter([np.nanmean(xb)], [np.nanmean(yb)], s=80, marker="*",
                   color="#F44336",  edgecolors="black", zorder=5)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved scatter plot → {output_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {TRACKING_A} ...")
    frames_a = load_tracking_csv(TRACKING_A)
    print(f"  {len(frames_a)} timepoints, "
          f"{np.mean([len(f['assigned_ids']) for f in frames_a]):.1f} mean cells/frame")

    print(f"Loading {TRACKING_B} ...")
    frames_b = load_tracking_csv(TRACKING_B)
    print(f"  {len(frames_b)} timepoints, "
          f"{np.mean([len(f['assigned_ids']) for f in frames_b]):.1f} mean cells/frame")

    if len(frames_a) != len(frames_b):
        print(f"Warning: different frame counts ({len(frames_a)} vs {len(frames_b)}). "
              f"Truncating to shorter sequence.")
        n = min(len(frames_a), len(frames_b))
        frames_a = frames_a[:n]
        frames_b = frames_b[:n]

    n_frames = len(frames_a)
    print(f"\nComputing metrics (k={K_NEIGHBOURS}) ...")

    metrics_a = compute_neighbour_continuity_observed(
        frames_a, k=K_NEIGHBOURS, box_size=BOX_SIZE, border_margin=BORDER_MARGIN,
        max_neighbour_distance=MAX_NEIGHBOUR_DISTANCE)
    metrics_b = compute_neighbour_continuity_observed(
        frames_b, k=K_NEIGHBOURS, box_size=BOX_SIZE, border_margin=BORDER_MARGIN,
        max_neighbour_distance=MAX_NEIGHBOUR_DISTANCE)

    means_a = _per_frame_means(metrics_a)
    means_b = _per_frame_means(metrics_b)

    # --- console summary ---------------------------------------------------
    print(f"\n{'─' * 66}")
    print(f"  {'Metric':<30}  {LABEL_A:>14}  {LABEL_B:>14}")
    print(f"  {'─'*30}  {'─'*14}  {'─'*14}")
    for key, label in [
        ("identity",          "Identity overlap"),
        ("weighted_identity", "Weighted identity"),
        ("rank_correlation",  "Rank correlation"),
    ]:
        ma = float(np.nanmean(means_a[key]))
        mb = float(np.nanmean(means_b[key]))
        winner = " ←" if ma > mb else (" ←" if mb > ma else "")
        print(f"  {label:<30}  {ma:>14.4f}  {mb:>14.4f}{winner}")
    print(f"{'─' * 66}")

    # --- who wins per metric? ----------------------------------------------
    winners = {}
    for key in ("identity", "weighted_identity", "rank_correlation"):
        ma = float(np.nanmean(means_a[key]))
        mb = float(np.nanmean(means_b[key]))
        if abs(ma - mb) < 0.001:
            winners[key] = "tie"
        else:
            winners[key] = LABEL_A if ma > mb else LABEL_B

    print(f"\n  Identity overlap winner:          {winners['identity']}")
    print(f"  Weighted identity overlap winner: {winners['weighted_identity']}")
    print(f"  Rank correlation winner:          {winners['rank_correlation']}")

    # --- save aggregate JSON -----------------------------------------------
    summary = {
        LABEL_A: {k: _summarise(means_a[k], LABEL_A)
                  for k in ("identity", "weighted_identity", "rank_correlation")},
        LABEL_B: {k: _summarise(means_b[k], LABEL_B)
                  for k in ("identity", "weighted_identity", "rank_correlation")},
        "winners": winners,
        "k_neighbours": K_NEIGHBOURS,
        "n_frames": n_frames,
    }
    with (OUTPUT_DIR / "comparison_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    # --- plots -------------------------------------------------------------
    plot_comparison(means_a, means_b, n_frames, OUTPUT_DIR / "comparison_timeseries.png")
    plot_metric_scatter(means_a, means_b, OUTPUT_DIR / "comparison_scatter.png")

    print(f"\nAll outputs saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
