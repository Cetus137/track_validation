"""Run many 2-timepoint simulations on a 1024×1024×256 volume with stochastic cell count.

Parameters are scaled from centre_stats_3d.yaml (128³ reference):
  - N_MEAN = 3324  (25.97 × 128 volume ratio, density preserved)
  - N_STD  = 86    (7.57 × sqrt(128))
  - min_distance = 25.61  (physical cell size, unchanged)
  - border_margin = 10    (from YAML border_margin, unchanged)

num_cells is sampled per run from Normal(N_MEAN, N_STD), rounded to int, min 1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tracking_validation import SimulationConfig, simulate_sequence
from tracking_validation.config import ConstraintConfig, MotionConfig, SamplingConfig
from tracking_validation.metrics import compute_neighbour_continuity

# ---------------------------------------------------------------------------
BOX_SIZE      = (1228.0, 1294.0, 256.0)
N_MEAN        = 3500
N_STD         = 289
N_RUNS        = 10          # O(N²) distances at N~3324 — reduce for quick tests
K_NEIGHBOURS            = 7
BORDER_MARGIN           = 0.0    # hull exclusion in Delaunay mode replaces fixed margin
MAX_NEIGHBOUR_DISTANCE  = 75   # hard distance cutoff for neighbourhood membership (None = use all k)
BASE_SEED               = 7
OUTPUT_DIR    = Path("outputs/neighbour_continuity")

SAMPLING = SamplingConfig(
    base_min_distance=25.61,  # from YAML min_distance
    density_alpha=0.0,        # uniform packing (no adaptive crowding)
    influence_radius=15.61,
    jitter_fraction=0.3,
    oversample_factor=2.0,
    max_attempts=50000,       # larger N needs more fallback attempts
)

CONSTRAINTS = ConstraintConfig(
    min_distance=15.61,
    strength=0.5,
    iterations=6,
)

MOTION = MotionConfig(
    speed_mean=2.706,              # median step size — exp(mu) from node3_theta1.14 lognormal fit
    speed_distribution="lognormal",
    speed_lognorm_sigma=0.749,    # fitted from node3_theta1.14 (171k steps)
    speed_step_std=0.0,
    dt=1.0,
    persistence_alpha=6.0,
    persistence_beta=2.0,
    directional_noise=0.0,
)
# ---------------------------------------------------------------------------


def sample_num_cells(rng: np.random.Generator) -> int:
    return max(1, int(round(rng.normal(N_MEAN, N_STD))))


def run_single(num_cells: int, seed: int) -> dict:
    config = SimulationConfig(
        num_cells=num_cells,
        num_timepoints=2,
        seed=seed,
        box_size=BOX_SIZE,
        sampling=SAMPLING,
        motion=MOTION,
        constraints=CONSTRAINTS,
    )
    result = simulate_sequence(config)
    metrics = compute_neighbour_continuity(
        result.frames, k=K_NEIGHBOURS,
        box_size=BOX_SIZE, border_margin=BORDER_MARGIN,
        max_neighbour_distance=MAX_NEIGHBOUR_DISTANCE,
        neighbourhood_mode="delaunay",
    )

    identity          = metrics["identity_overlap"][0]
    weighted_identity = metrics["weighted_identity_overlap"][0]
    correlation       = metrics["rank_correlation"][0]

    return {
        "seed": seed,
        "num_cells": num_cells,
        "identity_overlap_per_cell":          identity.tolist(),
        "weighted_identity_overlap_per_cell": weighted_identity.tolist(),
        "rank_correlation_per_cell":          [float(v) for v in correlation],
        "constraint_energies": result.energies.tolist(),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(BASE_SEED)
    runs = []

    for i in range(N_RUNS):
        seed = int(rng.integers(0, 2**31))
        num_cells = sample_num_cells(rng)
        print(f"  run {i+1:>3}/{N_RUNS}  cells={num_cells}  seed={seed}")
        runs.append(run_single(num_cells, seed))

    # --- aggregate across all runs -----------------------------------------
    all_identity          = np.concatenate([r["identity_overlap_per_cell"] for r in runs])
    all_weighted_identity = np.concatenate([r["weighted_identity_overlap_per_cell"] for r in runs])
    all_corr_flat = [v for r in runs for v in r["rank_correlation_per_cell"]]
    all_corr = np.array(all_corr_flat)
    valid_corr = all_corr[~np.isnan(all_corr)]
    all_n_cells = [r["num_cells"] for r in runs]

    aggregate = {
        "n_runs": N_RUNS,
        "box_size": BOX_SIZE,
        "n_mean": N_MEAN,
        "n_std": N_STD,
        "k_neighbours": K_NEIGHBOURS,
        "base_seed": BASE_SEED,
        "motion": {
            "speed_mean": MOTION.speed_mean,
            "speed_std": MOTION.speed_std,
            "speed_step_std": MOTION.speed_step_std,
            "dt": MOTION.dt,
            "persistence_alpha": MOTION.persistence_alpha,
            "persistence_beta": MOTION.persistence_beta,
            "directional_noise": MOTION.directional_noise,
        },
        "sampled_num_cells": {
            "mean": float(np.mean(all_n_cells)),
            "std":  float(np.std(all_n_cells)),
            "min":  int(np.min(all_n_cells)),
            "max":  int(np.max(all_n_cells)),
        },
        "identity_overlap": {
            "mean": float(np.nanmean(all_identity)),
            "std":  float(np.nanstd(all_identity)),
            "min":  float(np.nanmin(all_identity)),
            "max":  float(np.nanmax(all_identity)),
            "n_valid": int(np.sum(~np.isnan(all_identity))),
        },
        "weighted_identity_overlap": {
            "mean": float(np.nanmean(all_weighted_identity)),
            "std":  float(np.nanstd(all_weighted_identity)),
            "min":  float(np.nanmin(all_weighted_identity)),
            "max":  float(np.nanmax(all_weighted_identity)),
            "n_valid": int(np.sum(~np.isnan(all_weighted_identity))),
        },
        "rank_correlation": {
            "mean": float(np.nanmean(valid_corr)),
            "std":  float(np.nanstd(valid_corr)),
            "min":  float(np.nanmin(valid_corr)),
            "max":  float(np.nanmax(valid_corr)),
            "n_valid": int(len(valid_corr)),
        },
    }

    with (OUTPUT_DIR / "aggregate.json").open("w") as f:
        json.dump(aggregate, f, indent=2)

    with (OUTPUT_DIR / "runs.json").open("w") as f:
        json.dump(runs, f, indent=2)

    # Per-cell CSV across all runs
    with (OUTPUT_DIR / "per_cell_metrics.csv").open("w") as f:
        f.write("run,seed,num_cells,cell_id,identity_overlap,weighted_identity_overlap,rank_correlation\n")
        for run_idx, r in enumerate(runs):
            for cell_id, (ov, wov, rc) in enumerate(
                zip(r["identity_overlap_per_cell"],
                    r["weighted_identity_overlap_per_cell"],
                    r["rank_correlation_per_cell"])
            ):
                ov_str  = f"{ov:.6f}"  if not np.isnan(ov)  else "nan"
                wov_str = f"{wov:.6f}" if not np.isnan(wov) else "nan"
                rc_str  = f"{rc:.6f}"  if not np.isnan(rc)  else "nan"
                f.write(f"{run_idx},{r['seed']},{r['num_cells']},{cell_id},"
                        f"{ov_str},{wov_str},{rc_str}\n")

    io  = aggregate["identity_overlap"]
    wio = aggregate["weighted_identity_overlap"]
    rc  = aggregate["rank_correlation"]
    nc  = aggregate["sampled_num_cells"]
    print(f"\n{'─' * 64}")
    print(f"  {N_RUNS} runs  |  1024×1024×256 box  |  k={K_NEIGHBOURS}  |  "
          f"cells ~ N({N_MEAN},{N_STD})  |  margin={BORDER_MARGIN}")
    print(f"{'─' * 64}")
    print(f"  Sampled cells           mean={nc['mean']:.1f}  std={nc['std']:.1f}"
          f"  [{nc['min']}, {nc['max']}]")
    print(f"  Identity overlap        mean={io['mean']:.3f}  std={io['std']:.3f}"
          f"  [{io['min']:.2f}, {io['max']:.2f}]  (n_valid={io['n_valid']})")
    print(f"  Weighted identity ovlp  mean={wio['mean']:.3f}  std={wio['std']:.3f}"
          f"  [{wio['min']:.2f}, {wio['max']:.2f}]  (n_valid={wio['n_valid']})")
    print(f"  Rank correlation        mean={rc['mean']:.3f}  std={rc['std']:.3f}"
          f"  [{rc['min']:.2f}, {rc['max']:.2f}]  (n_valid={rc['n_valid']})")
    print(f"\nSaved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
