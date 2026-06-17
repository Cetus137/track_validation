"""Sweep tracking-error parameters on real tracking CSVs and compute
neighbour-continuity metrics for each combination.

Three levers are swept:
  - p_miss    : per-detection false-negative probability
  - lambda_fp : expected false positives added per frame (Poisson rate)
  - p_switch  : per-detection ID-switch probability

Two sweep modes (set with --mode):
  independent (default) — each lever swept alone, the other two held at zero.
                          Produces 3 × n_steps configurations.
  grid                  — full Cartesian product of all three ranges.
                          Produces n_steps³ configurations (can be large).

For every configuration the script:
  1. Injects errors into the input CSV (seeded, reproducible).
  2. Computes mean identity-overlap, weighted identity-overlap, and rank
     correlation across all frame pairs using compute_neighbour_continuity_observed.
  3. Saves the corrupted CSV (unless --no-save-csv is passed).
  4. Appends a row to sweep_results.csv.

Usage:
    python scripts/sweep_errors_real_data.py \\
        --input real_data/node1_tracks_minf0.1_appw0.05_disw0.05.csv

    python scripts/sweep_errors_real_data.py \\
        --input  real_data/skeleton_tracks_w5.csv \\
        --mode   grid \\
        --n-miss 5 --n-fp 5 --n-switch 5 \\
        --max-miss 0.20 --max-fp 200 --max-switch 0.20 \\
        --k 15 --border-margin 10 --max-neighbour-dist 75 \\
        --seed 42 --no-save-csv
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tracking_validation.errors import (
    _apply_false_positives,
    _apply_id_switches,
    _apply_merges,
    _apply_splits,
)
from tracking_validation.metrics import compute_neighbour_continuity_observed

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_N_STEPS           = 6
DEFAULT_MAX_MISS          = 0.25
DEFAULT_MAX_FP_RATE       = 0.25   # fraction of mean detections/frame
DEFAULT_MAX_SWITCH        = 0.25
DEFAULT_K                 = 7
DEFAULT_BORDER            = 0.0
DEFAULT_MAX_DIST          = 75.0
DEFAULT_BOX_MARGIN        = 10.0
DEFAULT_SEED              = 42
DEFAULT_NEIGHBOURHOOD_MODE = "delaunay"
# ---------------------------------------------------------------------------


# ── data loading ─────────────────────────────────────────────────────────────

def load_csv(path: Path) -> tuple[list[dict], pd.DataFrame, tuple[float, float, float]]:
    df = pd.read_csv(path)
    required = {"track_id", "t", "x", "y", "z"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}.  Found: {list(df.columns)}")

    box_size = (
        float(df["x"].max() + DEFAULT_BOX_MARGIN),
        float(df["y"].max() + DEFAULT_BOX_MARGIN),
        float(df["z"].max() + DEFAULT_BOX_MARGIN),
    )

    observed: list[dict] = []
    for t in sorted(df["t"].unique()):
        sub = df[df["t"] == t]
        observed.append({
            "positions":    sub[["x", "y", "z"]].to_numpy(dtype=float),
            "true_ids":     sub["track_id"].to_numpy(dtype=int),
            "assigned_ids": sub["track_id"].to_numpy(dtype=int),
            "row_indices":  sub.index.to_numpy(dtype=int),
        })

    return observed, df, box_size


# ── missed segmentation (variable N version) ─────────────────────────────────

def _apply_missed_variable(
    observed: list[dict],
    p_miss: float,
    rng: np.random.Generator,
) -> list[dict]:
    result = []
    for frame in observed:
        n = len(frame["positions"])
        keep = rng.random(n) >= p_miss
        idx  = np.where(keep)[0]
        new_frame = {
            "positions":    frame["positions"][idx],
            "true_ids":     frame["true_ids"][idx],
            "assigned_ids": frame["assigned_ids"][idx],
        }
        if "row_indices" in frame:
            new_frame["row_indices"] = frame["row_indices"][idx]
        result.append(new_frame)
    return result


# ── pad row_indices to match any new synthetic detections ────────────────────

def _pad_row_indices(observed: list[dict]) -> None:
    """Ensure every frame dict has row_indices the same length as positions,
    padding with -1 for synthetic detections."""
    for frame in observed:
        n_pos = len(frame["positions"])
        ri    = frame.get("row_indices", np.array([], dtype=int))
        if len(ri) < n_pos:
            pad = np.full(n_pos - len(ri), -1, dtype=int)
            frame["row_indices"] = np.concatenate([ri, pad])


# ── error injection ───────────────────────────────────────────────────────────

def inject_errors(
    original_frames: list[dict],
    p_miss: float,
    lambda_fp: float,
    p_switch: float,
    switch_k: int,
    box_size: tuple[float, float, float],
    id_offset: int,
    rng: np.random.Generator,
) -> list[dict]:
    """Deep-copy the frame list, apply all three error types, return result."""
    # deep copy so the original is untouched for the next grid point
    import copy
    observed = copy.deepcopy(original_frames)

    observed = _apply_missed_variable(observed, p_miss, rng)

    observed, _, next_id = _apply_merges(observed, 0.0, merge_id_start=id_offset, rng=rng)
    _pad_row_indices(observed)

    observed, _, next_id = _apply_splits(observed, 0.0, 5.0, split_id_start=next_id, rng=rng)
    _pad_row_indices(observed)

    observed, _, _ = _apply_false_positives(
        observed, lambda_fp, box_size, fp_id_start=next_id, rng=rng
    )
    _pad_row_indices(observed)

    observed, _ = _apply_id_switches(observed, p_switch, switch_k, rng)
    return observed


# ── metric calculation ────────────────────────────────────────────────────────

def compute_metrics(
    observed: list[dict],
    box_size: tuple[float, float, float],
    k: int,
    border_margin: float,
    max_neighbour_dist: float | None,
    neighbourhood_mode: str = DEFAULT_NEIGHBOURHOOD_MODE,
) -> tuple[float, float, float]:
    """Returns (mean_weighted_identity, mean_rank_corr, mean_track_survival)."""
    result = compute_neighbour_continuity_observed(
        observed,
        k=k,
        box_size=box_size,
        border_margin=border_margin,
        max_neighbour_distance=max_neighbour_dist,
        neighbourhood_mode=neighbourhood_mode,
    )
    w_identity = float(np.nanmean(result["weighted_identity_overlap"]))
    rank_corr  = float(np.nanmean(result["rank_correlation"]))
    survival   = float(np.nanmean(result["track_survival"]))
    return w_identity, rank_corr, survival


# ── CSV reconstruction ────────────────────────────────────────────────────────

def rebuild_dataframe(
    observed: list[dict],
    frames_t: list,
    original_df: pd.DataFrame,
) -> pd.DataFrame:
    extra_cols = [c for c in original_df.columns if c not in {"track_id", "t", "x", "y", "z"}]
    rows = []
    for frame, t_val in zip(observed, frames_t):
        positions    = frame["positions"]
        assigned_ids = frame["assigned_ids"]
        row_indices  = frame.get("row_indices", np.full(len(positions), -1, dtype=int))
        for i, (pos, aid) in enumerate(zip(positions, assigned_ids)):
            row: dict = {
                "track_id": int(aid),
                "t":        t_val,
                "x":        float(pos[0]),
                "y":        float(pos[1]),
                "z":        float(pos[2]),
            }
            ri = int(row_indices[i]) if i < len(row_indices) else -1
            if ri >= 0:
                for col in extra_cols:
                    row[col] = original_df.at[ri, col]
            else:
                for col in extra_cols:
                    row[col] = float("nan")
            rows.append(row)
    return pd.DataFrame(rows, columns=list(original_df.columns))


# ── heatmaps ──────────────────────────────────────────────────────────────────

def _plot_independent(
    results_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Three side-by-side subplots, one per lever, showing all three metrics."""
    levers = [
        ("p_miss",   "p_miss",  "p_miss (FN rate)"),
        ("p_fp",     "p_fp",    "p_fp (FP rate, fraction of mean dets/frame)"),
        ("p_switch", "p_switch","p_switch (ID switch rate)"),
    ]
    metric_keys = [
        ("weighted_identity_overlap", "Weighted identity overlap", "#4CAF50"),
        ("track_survival",            "Track survival",            "#9C27B0"),
        ("rank_correlation",          "Rank correlation",          "#FF9800"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    fig.suptitle("Independent sweep — real data", fontsize=12)

    for ax, (lever_filter, lever_col, lever_label) in zip(axes, levers):
        subset = results_df[results_df["sweep_lever"] == lever_filter].sort_values(lever_col)
        x = subset[lever_col].to_numpy()
        for metric_col, metric_label, color in metric_keys:
            y = subset[metric_col].to_numpy()
            ax.plot(x, y, "o-", color=color, lw=1.5, ms=5, label=metric_label)
        ax.set_xlabel(lever_label, fontsize=9)
        ax.set_ylabel("Metric value", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    path = output_dir / "sweep_independent.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def _plot_grid_heatmaps(
    results_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Heatmaps for each pair of levers (third fixed at 0), one metric per row."""
    pairs = [
        ("p_miss", "p_fp",    "p_switch", 0.0),
        ("p_miss", "p_switch","p_fp",     0.0),
        ("p_fp",   "p_switch","p_miss",   0.0),
    ]
    metric_keys = [
        ("weighted_identity_overlap", "Weighted identity overlap", "YlGn"),
        ("track_survival",            "Track survival",            "YlGn"),
        ("rank_correlation",          "Rank correlation",          "YlGn"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    fig.suptitle("Grid sweep heatmaps — real data (third lever = 0)", fontsize=12)

    for col, (a_col, b_col, fixed_col, fixed_val) in enumerate(pairs):
        subset = results_df[np.isclose(results_df[fixed_col], fixed_val, atol=1e-9)]
        if subset.empty:
            continue
        a_vals = np.sort(subset[a_col].unique())
        b_vals = np.sort(subset[b_col].unique())

        for row, (metric_col, metric_label, cmap) in enumerate(metric_keys):
            ax = axes[row, col]
            grid = np.full((len(a_vals), len(b_vals)), np.nan)
            for i, a in enumerate(a_vals):
                for j, b in enumerate(b_vals):
                    match = subset[
                        np.isclose(subset[a_col], a, atol=1e-9) &
                        np.isclose(subset[b_col], b, atol=1e-9)
                    ]
                    if not match.empty:
                        grid[i, j] = float(match[metric_col].iloc[0])

            im = ax.pcolormesh(b_vals, a_vals, grid, cmap=cmap,
                               vmin=0.0, vmax=1.0, shading="nearest")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if row == 0:
                ax.set_title(f"{a_col} × {b_col}\n{metric_label}", fontsize=9)
            else:
                ax.set_title(metric_label, fontsize=9)
            ax.set_xlabel(b_col, fontsize=8)
            ax.set_ylabel(a_col, fontsize=8)
            # annotate
            for i, a in enumerate(a_vals):
                for j, b in enumerate(b_vals):
                    v = grid[i, j]
                    if not np.isnan(v):
                        ax.text(b, a, f"{v:.2f}", ha="center", va="center",
                                fontsize=7, color="black" if v > 0.5 else "white")

    fig.tight_layout()
    path = output_dir / "sweep_grid_heatmaps.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep error parameters on a real tracking CSV and measure "
                    "neighbour-continuity metrics."
    )
    parser.add_argument("--input",    required=True,
                        help="Input tracking CSV path")
    parser.add_argument("--output-dir", default="",
                        help="Directory for outputs (default: outputs/<stem>_sweep/)")
    parser.add_argument("--mode",     choices=["independent", "grid"], default="independent",
                        help="independent: vary one lever at a time. "
                             "grid: full Cartesian product. (default: independent)")

    # sweep ranges
    parser.add_argument("--n-miss",   type=int,   default=DEFAULT_N_STEPS,
                        help="Steps in p_miss range (default %(default)s)")
    parser.add_argument("--n-fp",     type=int,   default=DEFAULT_N_STEPS,
                        help="Steps in lambda_fp range (default %(default)s)")
    parser.add_argument("--n-switch", type=int,   default=DEFAULT_N_STEPS,
                        help="Steps in p_switch range (default %(default)s)")
    parser.add_argument("--max-miss",    type=float, default=DEFAULT_MAX_MISS,
                        help="Max p_miss (default %(default)s)")
    parser.add_argument("--p-fp", type=float, default=DEFAULT_MAX_FP_RATE,
                        dest="max_fp_rate",
                        help="Max p_fp — FP rate as a fraction of mean detections/frame "
                             "(default %(default)s). Converted internally to lambda_fp.")
    parser.add_argument("--max-switch",  type=float, default=DEFAULT_MAX_SWITCH,
                        help="Max p_switch (default %(default)s)")
    parser.add_argument("--switch-k",   type=int,   default=3,
                        help="ID switches only among k nearest neighbours (default %(default)s)")

    # metrics settings
    parser.add_argument("--k",                  type=int,   default=DEFAULT_K,
                        help="Neighbour count k (default %(default)s)")
    parser.add_argument("--border-margin",      type=float, default=DEFAULT_BORDER,
                        help="Border exclusion margin (default %(default)s)")
    parser.add_argument("--max-neighbour-dist", type=float, default=DEFAULT_MAX_DIST,
                        help="Max neighbour distance (default %(default)s). "
                             "Pass 0 to disable.")
    parser.add_argument("--box-size",           type=float, nargs=3, default=None,
                        metavar=("X", "Y", "Z"),
                        help="Volume dimensions for FP placement and border masking. "
                             "Inferred from data if omitted.")

    parser.add_argument("--seed",        type=int,  default=DEFAULT_SEED)
    parser.add_argument("--no-save-csv", action="store_true",
                        help="Skip saving individual corrupted CSVs "
                             "(summary CSV and plots are always saved)")
    parser.add_argument("--neighbourhood-mode", default=DEFAULT_NEIGHBOURHOOD_MODE,
                        choices=["knn", "delaunay"],
                        help="Neighbourhood definition (default: %(default)s)")
    args = parser.parse_args()

    input_path = Path(args.input)

    # output directory
    out_dir = Path(args.output_dir) if args.output_dir else \
              Path("outputs") / f"{input_path.stem}_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_save_csv:
        csv_dir = out_dir / "csvs"
        csv_dir.mkdir(exist_ok=True)

    # ── load data ──────────────────────────────────────────────────────────
    print(f"Loading {input_path} ...")
    original_frames, original_df, inferred_box = load_csv(input_path)
    box_size    = tuple(args.box_size) if args.box_size else inferred_box
    frames_t    = sorted(original_df["t"].unique())
    id_offset   = int(original_df["track_id"].max()) + 1
    mean_dets   = np.mean([len(f["positions"]) for f in original_frames])
    max_nd      = args.max_neighbour_dist if args.max_neighbour_dist > 0 else None

    n_frames = len(original_frames)
    n_tracks = original_df["track_id"].nunique()
    print(f"  {n_frames} frames  {len(original_df):,} detections  "
          f"{n_tracks:,} tracks  mean {mean_dets:.0f}/frame")
    print(f"  Box: {box_size[0]:.1f} × {box_size[1]:.1f} × {box_size[2]:.1f}")
    print(f"  Max FP rate: {args.max_fp_rate:.3f} × {mean_dets:.0f} = "
          f"{args.max_fp_rate * mean_dets:.1f} FPs/frame   "
          f"Synthetic IDs start at {id_offset}")

    # ── build parameter grid ────────────────────────────────────────────────
    miss_range   = np.linspace(0.0, args.max_miss,     args.n_miss)
    p_fp_range   = np.linspace(0.0, args.max_fp_rate,  args.n_fp)
    switch_range = np.linspace(0.0, args.max_switch,   args.n_switch)

    if args.mode == "independent":
        # vary each lever individually, others held at 0
        configs = (
            [("p_miss",   m,    0.0, 0.0) for m    in miss_range] +
            [("p_fp",     0.0,  p,   0.0) for p    in p_fp_range] +
            [("p_switch", 0.0,  0.0, s  ) for s    in switch_range]
        )
    else:
        configs = [
            ("grid", m, p, s)
            for m, p, s in itertools.product(miss_range, p_fp_range, switch_range)
        ]

    total = len(configs)
    print(f"\nMode: {args.mode}  |  {total} configurations  |  seed={args.seed}")
    print(f"  k={args.k}  border={args.border_margin}  max_dist={max_nd}\n")

    # ── baseline metrics (no errors) ───────────────────────────────────────
    print("Computing baseline metrics (no errors) ...")
    t0 = time.time()
    base_wio, base_rc, base_survival = compute_metrics(
        original_frames, box_size, args.k, args.border_margin, max_nd,
        neighbourhood_mode=args.neighbourhood_mode,
    )
    print(f"  weighted={base_wio:.4f}  rank_corr={base_rc:.4f}  "
          f"survival={base_survival:.4f}  ({time.time()-t0:.1f}s)\n")

    # ── sweep ──────────────────────────────────────────────────────────────
    results: list[dict] = []

    for idx, (lever, p_miss, p_fp, p_switch) in enumerate(configs, 1):
        rng = np.random.default_rng(args.seed + idx)   # different seed per point
        lambda_fp = p_fp * mean_dets                   # convert rate → absolute count

        t0 = time.time()
        observed = inject_errors(
            original_frames,
            p_miss=p_miss,
            lambda_fp=lambda_fp,
            p_switch=p_switch,
            switch_k=args.switch_k,
            box_size=box_size,
            id_offset=id_offset,
            rng=rng,
        )
        wio, rc, survival = compute_metrics(
            observed, box_size, args.k, args.border_margin, max_nd,
            neighbourhood_mode=args.neighbourhood_mode,
        )
        elapsed = time.time() - t0

        n_after = sum(len(f["positions"]) for f in observed)
        row = {
            "sweep_lever":              lever,
            "p_miss":                   round(float(p_miss),    6),
            "p_fp":                     round(float(p_fp),      6),
            "lambda_fp":                round(float(lambda_fp), 6),
            "p_switch":                 round(float(p_switch),  6),
            "weighted_identity_overlap":round(wio,      6),
            "rank_correlation":         round(rc,       6),
            "track_survival":           round(survival, 6),
            "delta_weighted":           round(wio      - base_wio,      6),
            "delta_rank_corr":          round(rc        - base_rc,       6),
            "delta_survival":           round(survival  - base_survival, 6),
            "n_detections":             n_after,
        }
        results.append(row)

        print(f"  [{idx:>4}/{total}]  {lever:<10}  "
              f"pmiss={p_miss:.3f}  pfp={p_fp:.3f}  psw={p_switch:.3f}  |  "
              f"wio={wio:.4f} (Δ{wio-base_wio:+.3f})  "
              f"surv={survival:.4f} (Δ{survival-base_survival:+.3f})  "
              f"rc={rc:.4f} (Δ{rc-base_rc:+.3f})  "
              f"[{elapsed:.1f}s]")

        # save corrupted CSV
        if not args.no_save_csv:
            fname = (f"pmiss{p_miss:.3f}_pfp{p_fp:.3f}"
                     f"_psw{p_switch:.3f}_seed{args.seed + idx}.csv")
            out_csv = csv_dir / fname
            rebuild_dataframe(observed, frames_t, original_df).to_csv(out_csv, index=False)

    # ── save summary CSV ────────────────────────────────────────────────────
    results_df = pd.DataFrame(results)
    # prepend baseline row
    baseline_row = {
        "sweep_lever": "baseline",
        "p_miss": 0.0, "p_fp": 0.0, "lambda_fp": 0.0, "p_switch": 0.0,
        "weighted_identity_overlap": round(base_wio,      6),
        "rank_correlation":          round(base_rc,       6),
        "track_survival":            round(base_survival, 6),
        "delta_weighted": 0.0, "delta_rank_corr": 0.0, "delta_survival": 0.0,
        "n_detections": sum(len(f["positions"]) for f in original_frames),
    }
    results_df = pd.concat(
        [pd.DataFrame([baseline_row]), results_df], ignore_index=True
    )
    summary_path = out_dir / "sweep_results.csv"
    results_df.to_csv(summary_path, index=False)
    print(f"\nSaved results table → {summary_path}")

    # save config
    config_path = out_dir / "sweep_config.json"
    with config_path.open("w") as f:
        json.dump({
            "input":              str(input_path),
            "mode":               args.mode,
            "seed":               args.seed,
            "box_size":           list(box_size),
            "k":                  args.k,
            "neighbourhood_mode": args.neighbourhood_mode,
            "border_margin":      args.border_margin,
            "max_neighbour_dist": max_nd,
            "mean_dets_per_frame": float(mean_dets),
            "ranges": {
                "p_miss":    [float(miss_range[0]),   float(miss_range[-1]),   int(args.n_miss)],
                "p_fp":      [float(p_fp_range[0]),   float(p_fp_range[-1]),   int(args.n_fp)],
                "p_switch":  [float(switch_range[0]), float(switch_range[-1]), int(args.n_switch)],
            },
            "baseline": {
                "weighted_identity_overlap": base_wio,
                "rank_correlation":          base_rc,
                "track_survival":            base_survival,
            },
        }, f, indent=2)

    # ── plots ───────────────────────────────────────────────────────────────
    print("Generating plots ...")
    if args.mode == "independent":
        _plot_independent(results_df[results_df["sweep_lever"] != "baseline"], out_dir)
    else:
        _plot_grid_heatmaps(results_df[results_df["sweep_lever"] != "baseline"], out_dir)

    print(f"\nAll outputs in {out_dir}/")


if __name__ == "__main__":
    main()
