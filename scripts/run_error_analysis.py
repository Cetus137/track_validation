"""Run 2-timepoint simulations with simulated tracking errors and compare
ground truth vs observed neighbour continuity metrics.

Simulation parameters match run_neighbour_continuity.py (real-tissue scale:
1228×1294×256 box, N~3500 cells, lognormal motion, Delaunay neighbourhood).
Edit ERROR_CONFIG at the top to tune error rates.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tracking_validation import (
    ErrorConfig,
    SimulationConfig,
    apply_tracking_errors,
    simulate_sequence,
)
from tracking_validation.config import ConstraintConfig, MotionConfig, SamplingConfig
from tracking_validation.metrics import (
    compute_neighbour_continuity,
    compute_neighbour_continuity_observed,
)

# ---------------------------------------------------------------------------
BOX_SIZE               = (1228.0, 1294.0, 256.0)
N_MEAN                 = 3500
N_STD                  = 289
N_RUNS                 = 100   # reduce from 500 — each sim is O(N log N) at N~3500
K_NEIGHBOURS           = 7
BORDER_MARGIN          = 0.0
MAX_NEIGHBOUR_DISTANCE = 75
NEIGHBOURHOOD_MODE     = "delaunay"
BASE_SEED              = 7
OUTPUT_DIR             = Path(f"outputs/error_analysis_{NEIGHBOURHOOD_MODE}")

SAMPLING = SamplingConfig(
    base_min_distance=25.61,
    density_alpha=0.0,
    influence_radius=15.61,
    jitter_fraction=0.3,
    oversample_factor=2.0,
    max_attempts=50000,
)

CONSTRAINTS = ConstraintConfig(
    min_distance=15.61,
    strength=0.5,
    iterations=6,
)

MOTION = MotionConfig(
    speed_mean=2.706,              # exp(mu) from node3_theta1.14 lognormal fit
    speed_distribution="lognormal",
    speed_lognorm_sigma=0.749,    # fitted from node3_theta1.14 (171k steps)
    speed_step_std=0.0,
    dt=1.0,
    persistence_alpha=6.0,
    persistence_beta=2.0,
    directional_noise=0.0,
)

ERROR_CONFIG = ErrorConfig(
    p_miss=0.05,                    # 5% missed detection rate
    lambda_fp=round(0.01 * N_MEAN), # ~1% FP rate (35 per frame at N=3500)
    p_switch=0.02,                  # 2% ID switch rate
    switch_among_k=3,               # switches only among 3 nearest spatial neighbours
    p_merge=0.02,                   # 2% merge rate
    p_split=0.02,                   # 2% split rate
    split_distance=5.0,             # separation between split detections (world units)
)
# ---------------------------------------------------------------------------


def sample_num_cells(rng: np.random.Generator) -> int:
    return max(1, int(round(rng.normal(N_MEAN, N_STD))))


def _summarise(values: np.ndarray) -> dict:
    valid = values[~np.isnan(values)]
    if len(valid) == 0:
        return {"mean": float("nan"), "std": float("nan"),
                "min": float("nan"), "max": float("nan"), "n_valid": 0}
    return {
        "mean":    float(np.mean(valid)),
        "std":     float(np.std(valid)),
        "min":     float(np.min(valid)),
        "max":     float(np.max(valid)),
        "n_valid": int(len(valid)),
    }


def run_single(num_cells: int, sim_seed: int, error_seed: int) -> dict:
    config = SimulationConfig(
        num_cells=num_cells,
        num_timepoints=2,
        seed=sim_seed,
        box_size=BOX_SIZE,
        sampling=SAMPLING,
        motion=MOTION,
        constraints=CONSTRAINTS,
    )
    result = simulate_sequence(config)

    # ground truth metrics
    gt_metrics        = compute_neighbour_continuity(
        result.frames, k=K_NEIGHBOURS,
        box_size=BOX_SIZE, border_margin=BORDER_MARGIN,
        max_neighbour_distance=MAX_NEIGHBOUR_DISTANCE,
        neighbourhood_mode=NEIGHBOURHOOD_MODE,
    )
    gt_identity          = gt_metrics["identity_overlap"][0]          # (N,)
    gt_weighted_identity = gt_metrics["weighted_identity_overlap"][0] # (N,)
    gt_corr              = gt_metrics["rank_correlation"][0]          # (N,)

    # observed (error-corrupted) metrics
    error_rng = np.random.default_rng(error_seed)
    observed_frames, error_log = apply_tracking_errors(
        result.frames, ERROR_CONFIG, BOX_SIZE, error_rng
    )
    obs_metrics              = compute_neighbour_continuity_observed(
        observed_frames, k=K_NEIGHBOURS,
        box_size=BOX_SIZE, border_margin=BORDER_MARGIN,
        max_neighbour_distance=MAX_NEIGHBOUR_DISTANCE,
        neighbourhood_mode=NEIGHBOURHOOD_MODE,
    )
    obs_widentity            = obs_metrics["weighted_identity_overlap"]
    obs_corr                 = obs_metrics["rank_correlation"]
    obs_survival_val         = float(np.nanmean(obs_metrics["track_survival"]))

    return {
        "sim_seed": sim_seed,
        "error_seed": error_seed,
        "num_cells": num_cells,
        "n_missed":   len(error_log["missed"]),
        "n_fp":       len(error_log["false_positives"]),
        "n_switches": len(error_log["switches"]),
        "n_merges":   len(error_log["merges"]),
        "n_splits":   len(error_log["splits"]),
        "gt": {
            "identity_overlap":          _summarise(gt_identity),
            "weighted_identity_overlap": _summarise(gt_weighted_identity),
            "rank_correlation":          _summarise(gt_corr),
        },
        "observed": {
            "weighted_identity_overlap": _summarise(obs_widentity),
            "rank_correlation":          _summarise(obs_corr),
            "track_survival":            obs_survival_val,
        },
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(BASE_SEED)
    runs = []

    for i in range(N_RUNS):
        sim_seed   = int(rng.integers(0, 2**31))
        error_seed = int(rng.integers(0, 2**31))
        num_cells  = sample_num_cells(rng)
        print(f"  run {i+1:>3}/{N_RUNS}  cells={num_cells}")
        runs.append(run_single(num_cells, sim_seed, error_seed))

    # --- aggregate ---
    def pool(key1, key2):
        return np.array([r[key1][key2]["mean"] for r in runs])

    gt_io        = pool("gt",       "identity_overlap")
    gt_wio       = pool("gt",       "weighted_identity_overlap")
    gt_rc        = pool("gt",       "rank_correlation")
    obs_wio      = pool("observed", "weighted_identity_overlap")
    obs_rc       = pool("observed", "rank_correlation")
    obs_survival = np.array([r["observed"]["track_survival"] for r in runs])

    aggregate = {
        "n_runs":           N_RUNS,
        "box_size":         BOX_SIZE,
        "n_mean":           N_MEAN,
        "n_std":            N_STD,
        "k_neighbours":     K_NEIGHBOURS,
        "border_margin":    BORDER_MARGIN,
        "max_neighbour_distance": MAX_NEIGHBOUR_DISTANCE,
        "neighbourhood_mode": NEIGHBOURHOOD_MODE,
        "base_seed":        BASE_SEED,
        "motion": {
            "speed_mean":        MOTION.speed_mean,
            "speed_std":         MOTION.speed_std,
            "speed_step_std":    MOTION.speed_step_std,
            "dt":                MOTION.dt,
            "persistence_alpha": MOTION.persistence_alpha,
            "persistence_beta":  MOTION.persistence_beta,
            "directional_noise": MOTION.directional_noise,
        },
        "error_config": {
            "p_miss":         ERROR_CONFIG.p_miss,
            "lambda_fp":      ERROR_CONFIG.lambda_fp,
            "p_switch":       ERROR_CONFIG.p_switch,
            "switch_among_k": ERROR_CONFIG.switch_among_k,
            "p_merge":        ERROR_CONFIG.p_merge,
            "p_split":        ERROR_CONFIG.p_split,
            "split_distance": ERROR_CONFIG.split_distance,
        },
        "error_counts": {
            "missed_total":   int(sum(r["n_missed"]   for r in runs)),
            "fp_total":       int(sum(r["n_fp"]       for r in runs)),
            "switches_total": int(sum(r["n_switches"] for r in runs)),
            "merges_total":   int(sum(r["n_merges"]   for r in runs)),
            "splits_total":   int(sum(r["n_splits"]   for r in runs)),
        },
        "ground_truth": {
            "identity_overlap":          _summarise(gt_io),
            "weighted_identity_overlap": _summarise(gt_wio),
            "rank_correlation":          _summarise(gt_rc),
        },
        "observed": {
            "weighted_identity_overlap": _summarise(obs_wio),
            "rank_correlation":          _summarise(obs_rc),
            "track_survival":            _summarise(obs_survival),
        },
        "delta": {
            "weighted_identity_overlap_mean": float(np.nanmean(obs_wio - gt_wio)),
            "rank_correlation_mean":          float(np.nanmean(obs_rc  - gt_rc)),
        },
    }

    with (OUTPUT_DIR / "aggregate.json").open("w") as f:
        json.dump(aggregate, f, indent=2)

    with (OUTPUT_DIR / "runs.json").open("w") as f:
        json.dump(runs, f, indent=2)

    # Per-run CSV
    with (OUTPUT_DIR / "per_run_metrics.csv").open("w") as f:
        f.write("run,num_cells,n_missed,n_fp,n_switches,n_merges,n_splits,"
                "gt_identity_mean,gt_weighted_identity_mean,gt_corr_mean,"
                "obs_weighted_identity_mean,obs_corr_mean,obs_track_survival,"
                "delta_weighted_identity,delta_corr\n")
        for i, r in enumerate(runs):
            gt_i   = r["gt"]["identity_overlap"]["mean"]
            gt_wi  = r["gt"]["weighted_identity_overlap"]["mean"]
            gt_c   = r["gt"]["rank_correlation"]["mean"]
            obs_wi = r["observed"]["weighted_identity_overlap"]["mean"]
            obs_c  = r["observed"]["rank_correlation"]["mean"]
            obs_s  = r["observed"]["track_survival"]
            d_wi   = obs_wi - gt_wi if not (np.isnan(obs_wi) or np.isnan(gt_wi)) else float("nan")
            d_c    = obs_c  - gt_c  if not (np.isnan(obs_c)  or np.isnan(gt_c))  else float("nan")
            f.write(f"{i},{r['num_cells']},{r['n_missed']},{r['n_fp']},"
                    f"{r['n_switches']},{r['n_merges']},{r['n_splits']},"
                    f"{gt_i:.6f},{gt_wi:.6f},{gt_c:.6f},"
                    f"{obs_wi:.6f},{obs_c:.6f},{obs_s:.6f},{d_wi:.6f},{d_c:.6f}\n")

    ag = aggregate
    b = BOX_SIZE
    print(f"\n{'─' * 60}")
    print(f"  {N_RUNS} runs  |  {b[0]:.0f}×{b[1]:.0f}×{b[2]:.0f}  |  "
          f"{NEIGHBOURHOOD_MODE}  |  k={K_NEIGHBOURS}  |  cells ~ N({N_MEAN},{N_STD})")
    print(f"{'─' * 60}")
    ec = ag["error_counts"]
    print(f"  Total errors:  {ec['missed_total']} missed  "
          f"{ec['fp_total']} FP  {ec['switches_total']} switches  "
          f"{ec['merges_total']} merges  {ec['splits_total']} splits")
    print(f"{'─' * 60}")
    gt_s  = ag["ground_truth"]
    obs_s = ag["observed"]
    d     = ag["delta"]
    print(f"  {'Metric':<32} {'Ground truth':>14}  {'Observed':>10}  {'Delta':>8}")
    print(f"  {'─'*32}  {'─'*14}  {'─'*10}  {'─'*8}")
    print(f"  {'Identity overlap (mean)':<32} "
          f"{gt_s['identity_overlap']['mean']:>14.3f}  "
          f"{'—':>10}  "
          f"{'—':>8}")
    print(f"  {'Weighted identity ovlp (mean)':<32} "
          f"{gt_s['weighted_identity_overlap']['mean']:>14.3f}  "
          f"{obs_s['weighted_identity_overlap']['mean']:>10.3f}  "
          f"{d['weighted_identity_overlap_mean']:>+8.3f}")
    print(f"  {'Track survival (mean)':<32} "
          f"{'—':>14}  "
          f"{obs_s['track_survival']['mean']:>10.3f}  "
          f"{'—':>8}")
    print(f"  {'Rank correlation (mean)':<32} "
          f"{gt_s['rank_correlation']['mean']:>14.3f}  "
          f"{obs_s['rank_correlation']['mean']:>10.3f}  "
          f"{d['rank_correlation_mean']:>+8.3f}")
    print(f"\nSaved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
