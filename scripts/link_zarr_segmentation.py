"""Link 3D instance segmentations across time from a 4D zarr volume.

Loads a zarr array of shape (T, Z, Y, X) with integer labels (0=background),
extracts centroids for every label in every frame, and links them across
consecutive frame pairs using greedy nearest-neighbour matching.

Outputs a tracking CSV compatible with run_real_data_metrics.py.
Optionally computes and plots neighbour-continuity metrics immediately after.

Usage:
    Edit ZARR_PATH, OUTPUT_DIR, and the constants below, then run:
        python scripts/link_zarr_segmentation.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr
from scipy.ndimage import center_of_mass
from scipy.spatial import KDTree

from tracking_validation.metrics import compute_neighbour_continuity_observed

# ---------------------------------------------------------------------------
# --- Edit these paths and settings ------------------------------------------
# ---------------------------------------------------------------------------
ZARR_PATH   = Path("data/my_segmentation.zarr")
OUTPUT_DIR  = Path("outputs/zarr_linking")

TIME_AXIS          = 0       # axis index for T; array is expected (T, Z, Y, X)
MAX_LINK_DISTANCE  = 50.0   # max Euclidean distance (voxels) to link centroids

# Neighbour-continuity metrics
RUN_METRICS            = True   # set False to skip metrics after linking
K_NEIGHBOURS           = 15
BORDER_MARGIN          = 10.0
MAX_NEIGHBOUR_DISTANCE = 75.0
BOX_SIZE               = None   # None = auto-detect from zarr shape as (Lx, Ly, Lz)

# CSV column names — must match run_real_data_metrics.py
COL_ID = "track_id"
COL_T  = "t"
COL_X  = "x"
COL_Y  = "y"
COL_Z  = "z"
# ---------------------------------------------------------------------------


def open_zarr(path: Path, time_axis: int):
    """Open a zarr store and return (array_TZYXorder, n_timepoints, (Z,Y,X) shape).

    Handles both zarr.Array stores and zarr.Group stores (picks the first
    array child of a Group). Transposes so that time is always axis 0.
    """
    store = zarr.open(str(path), mode="r")
    if isinstance(store, zarr.Group):
        arr = next(
            v for v in store.values() if isinstance(v, zarr.Array)
        )
    else:
        arr = store

    if time_axis != 0:
        ndim = arr.ndim
        order = [time_axis] + [i for i in range(ndim) if i != time_axis]
        arr = arr.transpose(order)

    n_t = arr.shape[0]
    z_dim, y_dim, x_dim = arr.shape[1], arr.shape[2], arr.shape[3]
    return arr, n_t, (z_dim, y_dim, x_dim)


def extract_frame_centroids(
    frame: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract centroids for all non-zero labels in a (Z, Y, X) label array.

    Returns:
        centroids_xyz : (N, 3) float64  — columns are (x, y, z)
        label_ids     : (N,)  int64     — the label values in the same row order
    """
    labels = np.unique(frame)
    labels = labels[labels != 0]
    if len(labels) == 0:
        return np.zeros((0, 3), dtype=float), np.zeros(0, dtype=np.int64)

    # Single-pass extraction: center_of_mass with index list
    centroids_zyx = center_of_mass(frame > 0, labels=frame, index=labels)
    centroids_zyx = np.array(centroids_zyx, dtype=float)   # (N, 3): z, y, x

    # Reorder to XYZ convention used throughout this project
    centroids_xyz = centroids_zyx[:, [2, 1, 0]]            # (N, 3): x, y, z

    return centroids_xyz, labels.astype(np.int64)


def greedy_nn_link(
    centroids_t: np.ndarray,    # (N0, 3) XYZ positions at frame t
    track_ids_t: np.ndarray,    # (N0,)   global track IDs at frame t
    centroids_t1: np.ndarray,   # (N1, 3) XYZ positions at frame t+1
    max_link_distance: float,
    next_track_id: int,
) -> tuple[np.ndarray, int]:
    """Greedily link t+1 centroids to their nearest neighbour in frame t.

    Conflict resolution: when two t+1 cells compete for the same t cell,
    the closest one wins and the other receives a new track ID.
    Unmatched t+1 cells also receive new track IDs.
    Unmatched t cells (track ends) are silently ignored.

    Returns:
        track_ids_t1  : (N1,) int64   — track IDs for each t+1 cell
        next_track_id : updated counter
    """
    tree = KDTree(centroids_t)
    dists, indices = tree.query(
        centroids_t1, k=1, distance_upper_bound=max_link_distance,
        workers=1,
    )
    # indices[i] == len(centroids_t) when no neighbour within max_link_distance

    # Group t+1 cells by which t cell they matched
    candidates: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for t1_idx, (dist, t_idx) in enumerate(zip(dists, indices)):
        if dist < np.inf:
            candidates[int(t_idx)].append((float(dist), t1_idx))

    # Resolve conflicts: closest wins, losers get new IDs
    winner_t1: dict[int, int] = {}   # t1_idx → track_id from t
    losers: set[int] = set()
    for t_idx, contenders in candidates.items():
        contenders.sort(key=lambda x: x[0])
        winner_t1[contenders[0][1]] = int(track_ids_t[t_idx])
        for _, loser_t1_idx in contenders[1:]:
            losers.add(loser_t1_idx)

    # Assign final track IDs for all t+1 cells
    track_ids_t1 = np.empty(len(centroids_t1), dtype=np.int64)
    for t1_idx in range(len(centroids_t1)):
        if t1_idx in winner_t1:
            track_ids_t1[t1_idx] = winner_t1[t1_idx]
        else:
            track_ids_t1[t1_idx] = next_track_id
            next_track_id += 1

    return track_ids_t1, next_track_id


def build_frames_list(
    arr,
    n_t: int,
    max_link_distance: float,
) -> tuple[list[dict], pd.DataFrame]:
    """Iterate over all timepoints, extract centroids, and run greedy linking.

    Returns:
        frames     : list of T dicts [{positions (N,3), assigned_ids (N,)}, ...]
                     compatible with compute_neighbour_continuity_observed
        tracks_df  : DataFrame with columns [track_id, t, x, y, z]
    """
    rows: list[dict] = []
    next_track_id = 1

    # --- Frame 0: seed all cells with fresh track IDs ---
    print(f"  t=0 ...", end="", flush=True)
    frame0 = np.asarray(arr[0])
    centroids_prev, labels_prev = extract_frame_centroids(frame0)
    del frame0
    n_prev = len(centroids_prev)
    print(f" {n_prev} cells")

    track_ids_prev = np.arange(
        next_track_id, next_track_id + n_prev, dtype=np.int64
    )
    next_track_id += n_prev
    for cxyz, tid in zip(centroids_prev, track_ids_prev):
        rows.append({COL_ID: int(tid), COL_T: 0,
                     COL_X: cxyz[0], COL_Y: cxyz[1], COL_Z: cxyz[2]})

    # --- Frames 1..T-1 ---
    for t in range(1, n_t):
        print(f"  t={t} ...", end="", flush=True)
        frame_t = np.asarray(arr[t])
        centroids_curr, labels_curr = extract_frame_centroids(frame_t)
        del frame_t
        n_curr = len(centroids_curr)
        print(f" {n_curr} cells")

        if n_prev == 0 or n_curr == 0:
            track_ids_curr = np.arange(
                next_track_id, next_track_id + n_curr, dtype=np.int64
            )
            next_track_id += n_curr
        else:
            track_ids_curr, next_track_id = greedy_nn_link(
                centroids_prev, track_ids_prev,
                centroids_curr,
                max_link_distance, next_track_id,
            )

        for cxyz, tid in zip(centroids_curr, track_ids_curr):
            rows.append({COL_ID: int(tid), COL_T: t,
                         COL_X: cxyz[0], COL_Y: cxyz[1], COL_Z: cxyz[2]})

        centroids_prev = centroids_curr
        labels_prev    = labels_curr
        track_ids_prev = track_ids_curr
        n_prev         = n_curr

    tracks_df = pd.DataFrame(rows, columns=[COL_ID, COL_T, COL_X, COL_Y, COL_Z])

    # Build frames list for metrics (same format as load_tracking_csv)
    frames = []
    for t in sorted(tracks_df[COL_T].unique()):
        sub = tracks_df[tracks_df[COL_T] == t].reset_index(drop=True)
        frames.append({
            "positions":    sub[[COL_X, COL_Y, COL_Z]].to_numpy(dtype=float),
            "assigned_ids": sub[COL_ID].to_numpy(dtype=int),
        })

    return frames, tracks_df


def run_metrics_and_plot(
    frames: list[dict],
    box_size: tuple[float, float, float],
    n_frames: int,
    output_dir: Path,
) -> None:
    """Compute neighbour-continuity metrics and produce plots."""
    n_pairs = n_frames - 1
    frame_pairs = np.arange(n_pairs)

    print(f"\nComputing metrics  k={K_NEIGHBOURS}  margin={BORDER_MARGIN}"
          f"  max_dist={MAX_NEIGHBOUR_DISTANCE} ...")
    metrics = compute_neighbour_continuity_observed(
        frames,
        k=K_NEIGHBOURS,
        box_size=box_size,
        border_margin=BORDER_MARGIN,
        max_neighbour_distance=MAX_NEIGHBOUR_DISTANCE,
    )

    identity   = np.nanmean(metrics["identity_overlap"],          axis=1)
    w_identity = np.nanmean(metrics["weighted_identity_overlap"], axis=1)
    rank_corr  = np.nanmean(metrics["rank_correlation"],          axis=1)
    n_valid    = np.sum(~np.isnan(metrics["identity_overlap"]),   axis=1).astype(float)

    # --- per-pair CSV --------------------------------------------------------
    csv_path = output_dir / "per_pair_metrics.csv"
    with csv_path.open("w") as f:
        f.write("frame_pair,t0,t1,identity_overlap,weighted_identity_overlap,"
                "rank_correlation,n_valid_cells\n")
        for i in range(n_pairs):
            f.write(f"{i},{i},{i+1},"
                    f"{identity[i]:.6f},{w_identity[i]:.6f},"
                    f"{rank_corr[i]:.6f},{int(n_valid[i])}\n")
    print(f"Saved per-pair CSV → {csv_path}")

    # --- summary JSON --------------------------------------------------------
    summary = {
        "n_frames": n_frames,
        "n_pairs": n_pairs,
        "k_neighbours": K_NEIGHBOURS,
        "border_margin": BORDER_MARGIN,
        "max_neighbour_distance": MAX_NEIGHBOUR_DISTANCE,
        "box_size": list(box_size),
        "identity_overlap": {
            "mean": float(np.nanmean(identity)), "std": float(np.nanstd(identity)),
            "min":  float(np.nanmin(identity)),  "max": float(np.nanmax(identity)),
        },
        "weighted_identity_overlap": {
            "mean": float(np.nanmean(w_identity)), "std": float(np.nanstd(w_identity)),
            "min":  float(np.nanmin(w_identity)),  "max": float(np.nanmax(w_identity)),
        },
        "rank_correlation": {
            "mean": float(np.nanmean(rank_corr)), "std": float(np.nanstd(rank_corr)),
            "min":  float(np.nanmin(rank_corr)),  "max": float(np.nanmax(rank_corr)),
        },
    }
    with (output_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    # --- time-series plot (4 panels) -----------------------------------------
    metrics_to_plot = [
        (identity,   "Identity overlap",          0.0,  1.0,  "#2196F3"),
        (w_identity, "Weighted identity overlap",  0.0,  1.0,  "#4CAF50"),
        (rank_corr,  "Rank correlation",          -1.0,  1.0,  "#FF9800"),
        (n_valid,    "Valid cells per pair",       None, None, "#9C27B0"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(
        f"Zarr linking — neighbour continuity per frame pair\n"
        f"k={K_NEIGHBOURS}  border_margin={BORDER_MARGIN}  "
        f"max_dist={MAX_NEIGHBOUR_DISTANCE}  ({n_frames} frames)",
        fontsize=11,
    )
    for ax, (vals, label, ymin, ymax, color) in zip(axes, metrics_to_plot):
        ax.plot(frame_pairs, vals, color=color, lw=1.5, alpha=0.9)
        ax.scatter(frame_pairs, vals, s=18, color=color, alpha=0.7, zorder=4)
        if len(vals) >= 5:
            kernel = np.ones(5) / 5
            padded = np.pad(vals.astype(float), 2, mode="edge")
            rolling = np.convolve(padded, kernel, mode="valid")
            ax.plot(frame_pairs, rolling, color=color, lw=2.5, alpha=0.4,
                    ls="--", label="5-pair rolling mean")
        overall_mean = float(np.nanmean(vals))
        ax.axhline(overall_mean, color=color, lw=1.0, ls=":", alpha=0.7,
                   label=f"mean = {overall_mean:.3f}")
        ax.set_ylabel(label, fontsize=9)
        if ymin is not None:
            ax.set_ylim(ymin - 0.02, ymax + 0.02)
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)
        for band_start in range(0, n_pairs, 20):
            ax.axvspan(band_start, min(band_start + 10, n_pairs),
                       color="grey", alpha=0.04)
    axes[-1].set_xlabel("Frame pair index  (t → t+1)", fontsize=9)
    fig.tight_layout()
    ts_path = output_dir / "metrics_timeseries.png"
    fig.savefig(ts_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved time-series plot → {ts_path}")

    # --- scatter plot --------------------------------------------------------
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4))
    fig2.suptitle("Metric space — one point per frame pair", fontsize=11)
    scatter_kw = dict(s=30, alpha=0.7, c=frame_pairs, cmap="viridis")
    sc = axes2[0].scatter(identity, rank_corr, **scatter_kw)
    axes2[0].set_xlabel("Identity overlap", fontsize=9)
    axes2[0].set_ylabel("Rank correlation", fontsize=9)
    axes2[0].grid(True, alpha=0.3)
    fig2.colorbar(sc, ax=axes2[0], label="frame pair index")
    sc2 = axes2[1].scatter(identity, w_identity, **scatter_kw)
    axes2[1].set_xlabel("Identity overlap", fontsize=9)
    axes2[1].set_ylabel("Weighted identity overlap", fontsize=9)
    axes2[1].grid(True, alpha=0.3)
    fig2.colorbar(sc2, ax=axes2[1], label="frame pair index")
    fig2.tight_layout()
    scatter_path = output_dir / "metrics_scatter.png"
    fig2.savefig(scatter_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved scatter plot → {scatter_path}")

    # --- summary jitter strip + errorbar plot --------------------------------
    metric_labels = ["Identity\noverlap", "Weighted identity\noverlap", "Rank\ncorrelation"]
    means  = [float(np.nanmean(identity)), float(np.nanmean(w_identity)), float(np.nanmean(rank_corr))]
    stds   = [float(np.nanstd(identity)),  float(np.nanstd(w_identity)),  float(np.nanstd(rank_corr))]
    colors = ["#2196F3", "#4CAF50", "#FF9800"]

    rng_jitter = np.random.default_rng(42)
    fig3, ax3 = plt.subplots(figsize=(6, 5))
    x = np.arange(len(metric_labels))
    for xi, (vals_i, color) in enumerate(zip([identity, w_identity, rank_corr], colors)):
        jitter = rng_jitter.uniform(-0.15, 0.15, size=len(vals_i))
        ax3.scatter(xi + jitter, vals_i, s=20, color=color, alpha=0.55, zorder=3)
    for xi, (m, s, color) in enumerate(zip(means, stds, colors)):
        ax3.errorbar(xi, m, yerr=s, fmt="o", color="black",
                     markersize=7, capsize=8, capthick=2, elinewidth=2, zorder=5)
        ax3.text(xi, m + s + 0.005, f"{m:.3f} ± {s:.3f}",
                 ha="center", va="bottom", fontsize=9, color="black")
    ax3.set_xticks(x)
    ax3.set_xticklabels(metric_labels, fontsize=10)
    ax3.set_ylabel("Score", fontsize=10)
    all_vals_flat = np.concatenate([identity, w_identity, rank_corr])
    ypad = (np.nanmax(all_vals_flat) - np.nanmin(all_vals_flat)) * 0.15
    ax3.set_ylim(np.nanmin(all_vals_flat) - ypad, np.nanmax(all_vals_flat) + ypad)
    ax3.set_title(
        f"Neighbour continuity — mean ± std across {n_pairs} frame pairs\n"
        f"k={K_NEIGHBOURS}  border_margin={BORDER_MARGIN}  max_dist={MAX_NEIGHBOUR_DISTANCE}",
        fontsize=10,
    )
    ax3.grid(True, axis="y", alpha=0.3)
    fig3.tight_layout()
    summary_path = output_dir / "metrics_summary.png"
    fig3.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close(fig3)
    print(f"Saved summary plot → {summary_path}")

    # console summary
    print(f"\n{'─' * 56}")
    print(f"  {'Metric':<30}  {'Mean':>7}  {'Std':>6}  {'Min':>6}  {'Max':>6}")
    print(f"  {'─'*30}  {'─'*7}  {'─'*6}  {'─'*6}  {'─'*6}")
    for vals, label, *_ in metrics_to_plot[:3]:
        print(f"  {label:<30}  {np.nanmean(vals):>7.4f}  "
              f"{np.nanstd(vals):>6.4f}  {np.nanmin(vals):>6.4f}  "
              f"{np.nanmax(vals):>6.4f}")
    print(f"{'─' * 56}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Opening {ZARR_PATH} ...")
    arr, n_t, (z_dim, y_dim, x_dim) = open_zarr(ZARR_PATH, TIME_AXIS)
    print(f"  shape={arr.shape}  dtype={arr.dtype}  chunks={arr.chunks}")
    print(f"  {n_t} timepoints  spatial={z_dim}×{y_dim}×{x_dim} (Z×Y×X)")

    if BOX_SIZE is None:
        effective_box_size = (float(x_dim), float(y_dim), float(z_dim))
        print(f"  Auto-detected BOX_SIZE = {effective_box_size}  (Lx, Ly, Lz)")
    else:
        effective_box_size = BOX_SIZE
        print(f"  Using BOX_SIZE = {effective_box_size}")

    print(f"\nExtracting centroids and linking  (max_link_distance={MAX_LINK_DISTANCE}) ...")
    frames, tracks_df = build_frames_list(arr, n_t, MAX_LINK_DISTANCE)

    output_csv = OUTPUT_DIR / "linked_tracks.csv"
    tracks_df.to_csv(output_csv, index=False)

    n_unique_tracks = tracks_df[COL_ID].nunique()
    mean_cells = tracks_df.groupby(COL_T).size().mean()
    print(f"\nLinked tracking results:")
    print(f"  Total rows        : {len(tracks_df)}")
    print(f"  Unique track IDs  : {n_unique_tracks}")
    print(f"  Mean cells/frame  : {mean_cells:.1f}")
    print(f"  Saved CSV → {output_csv}")

    if RUN_METRICS:
        run_metrics_and_plot(frames, effective_box_size, n_t, OUTPUT_DIR)

    print(f"\nAll outputs saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
