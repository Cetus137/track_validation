"""Sweep tracking error parameters on 2D grids and produce heatmaps.

Four 2D grids are swept, one pair of error types at a time:
  1. p_miss  ×  lambda_fp    (p_switch=0)
  2. p_miss  ×  p_switch     (lambda_fp=0)
  3. lambda_fp  ×  p_switch  (p_miss=0)
  4. p_merge  ×  p_split     (all other errors=0)

Each grid point runs N_RUNS_PER_POINT simulations.
Edit the RANGE and N_RUNS_PER_POINT constants at the top to tune resolution vs speed.

Outputs saved to outputs/error_sweep_grid/:
  grid_miss_fp.npz        — numpy arrays for each metric on the miss×fp grid
  grid_miss_switch.npz
  grid_fp_switch.npz
  grid_merge_split.npz
  heatmaps.png            — 5-row × 4-column heatmap figure
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
# Simulation parameters — matched to run_neighbour_continuity.py (real-tissue scale)
# ---------------------------------------------------------------------------
BOX_SIZE              = (1228.0, 1294.0, 256.0)
N_MEAN                = 3500
N_STD                 = 289
N_RUNS_PER_POINT      = 5        # sims per grid point; keep small at N~3500 (Delaunay is O(N log N))
K_NEIGHBOURS          = 7        # used only in knn mode
BORDER_MARGIN         = 0.0
MAX_NEIGHBOUR_DISTANCE = 75      # hard distance cutoff (world units)
NEIGHBOURHOOD_MODE    = "delaunay"  # "knn" or "delaunay"
BASE_SEED             = 7
OUTPUT_DIR            = Path(f"outputs/error_sweep_grid_{NEIGHBOURHOOD_MODE}")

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

# ---------------------------------------------------------------------------
# Parameter ranges — adjust n_steps for resolution
# ---------------------------------------------------------------------------
MISS_RANGE   = np.linspace(0.0, 0.25, 10)          # p_miss
FP_RANGE     = np.linspace(0.0, 0.25 * N_MEAN, 10) # lambda_fp
SWITCH_RANGE = np.linspace(0.0, 0.25, 10)          # p_switch
MERGE_RANGE  = np.linspace(0.0, 0.25, 10)          # p_merge
SPLIT_RANGE  = np.linspace(0.0, 0.25, 10)          # p_split
SWITCH_K     = 1                                    # switch_among_k (fixed)
SPLIT_DIST   = 5.0                                  # split_distance (fixed)
# ---------------------------------------------------------------------------


def _sample_num_cells(rng: np.random.Generator) -> int:
    return max(1, int(round(rng.normal(N_MEAN, N_STD))))


def _summarise(values: np.ndarray) -> tuple[float, float]:
    """Return (mean, std) ignoring NaN."""
    valid = values[~np.isnan(values)]
    if len(valid) == 0:
        return float("nan"), float("nan")
    return float(np.mean(valid)), float(np.std(valid))


def _run_grid_point(
    error_config: ErrorConfig,
    point_seed: int,
) -> tuple[float, float, float, float, float, float]:
    """Run N_RUNS_PER_POINT simulations and return mean metrics.

    Returns (gt_identity, gt_weighted_identity, gt_corr, obs_weighted_identity, obs_corr, obs_survival).
    """
    rng = np.random.default_rng(point_seed)
    gt_ios, gt_wios, gt_rcs, obs_wios, obs_rcs, obs_survivals = [], [], [], [], [], []

    for _ in range(N_RUNS_PER_POINT):
        sim_seed   = int(rng.integers(0, 2**31))
        error_seed = int(rng.integers(0, 2**31))
        num_cells  = _sample_num_cells(rng)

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

        gt = compute_neighbour_continuity(
            result.frames, k=K_NEIGHBOURS,
            box_size=BOX_SIZE, border_margin=BORDER_MARGIN,
            max_neighbour_distance=MAX_NEIGHBOUR_DISTANCE,
            neighbourhood_mode=NEIGHBOURHOOD_MODE,
        )
        gt_ios.append(float(np.nanmean(gt["identity_overlap"])))
        gt_wios.append(float(np.nanmean(gt["weighted_identity_overlap"])))
        gt_rcs.append(float(np.nanmean(gt["rank_correlation"])))

        error_rng = np.random.default_rng(error_seed)
        observed, _ = apply_tracking_errors(result.frames, error_config, BOX_SIZE, error_rng)
        obs = compute_neighbour_continuity_observed(
            observed, k=K_NEIGHBOURS,
            box_size=BOX_SIZE, border_margin=BORDER_MARGIN,
            max_neighbour_distance=MAX_NEIGHBOUR_DISTANCE,
            neighbourhood_mode=NEIGHBOURHOOD_MODE,
        )
        obs_wios.append(float(np.nanmean(obs["weighted_identity_overlap"])))
        obs_rcs.append(float(np.nanmean(obs["rank_correlation"])))
        obs_survivals.append(float(np.nanmean(obs["track_survival"])))

    return (
        float(np.mean(gt_ios)),
        float(np.mean(gt_wios)),
        float(np.nanmean(gt_rcs)),
        float(np.mean(obs_wios)),
        float(np.nanmean(obs_rcs)),
        float(np.nanmean(obs_survivals)),
    )


def _run_2d_grid(
    a_range: np.ndarray,
    b_range: np.ndarray,
    make_config,           # callable(a, b) -> ErrorConfig
    grid_seed: int,
    label_a: str,
    label_b: str,
) -> dict[str, np.ndarray]:
    """Sweep a 2D grid and return result arrays of shape (len(a), len(b))."""
    na, nb = len(a_range), len(b_range)
    gt_identity          = np.zeros((na, nb))
    gt_weighted_identity = np.zeros((na, nb))
    gt_corr              = np.zeros((na, nb))
    obs_weighted_identity = np.zeros((na, nb))
    obs_corr             = np.zeros((na, nb))
    obs_survival         = np.zeros((na, nb))

    total = na * nb
    done  = 0

    for i, a in enumerate(a_range):
        for j, b in enumerate(b_range):
            done += 1
            point_seed = grid_seed + i * nb + j
            cfg = make_config(float(a), float(b))
            gt_io, gt_wio, gt_rc, obs_wio, obs_rc, obs_surv = _run_grid_point(cfg, point_seed)
            gt_identity[i, j]           = gt_io
            gt_weighted_identity[i, j]  = gt_wio
            gt_corr[i, j]               = gt_rc
            obs_weighted_identity[i, j] = obs_wio
            obs_corr[i, j]              = obs_rc
            obs_survival[i, j]          = obs_surv
            print(f"    [{label_a}={a:.3f}, {label_b}={b:.3f}]  "
                  f"{done:>3}/{total}  "
                  f"Δwio={obs_wio - gt_wio:+.3f}  Δrc={obs_rc - gt_rc:+.3f}  surv={obs_surv:.3f}")

    return {
        "gt_identity":             gt_identity,
        "gt_weighted_identity":    gt_weighted_identity,
        "gt_corr":                 gt_corr,
        "obs_identity":            obs_weighted_identity,
        "obs_corr":                obs_corr,
        "obs_survival":            obs_survival,
        "delta_weighted_identity": obs_weighted_identity - gt_weighted_identity,
        "delta_corr":              obs_corr - gt_corr,
        "a_range":                 a_range,
        "b_range":                 b_range,
    }


def _plot_heatmaps(
    grids: list[tuple[str, str, str, dict]],
    output_path: Path,
) -> None:
    """Plot a 5×N_grids heatmap figure.

    Rows: observed WIO / Δ WIO / observed track survival / observed RC / Δ RC.
    Δ rows share a symmetric colorbar scale across all columns.
    Uses pcolormesh for correct axis-coordinate alignment.
    """
    n_grids = len(grids)

    # pre-compute shared symmetric limits for Δ rows across all grids
    delta_wio_abs_max = max(np.nanmax(np.abs(g["delta_weighted_identity"])) for _, _, _, g in grids)
    delta_rc_abs_max  = max(np.nanmax(np.abs(g["delta_corr"]))              for _, _, _, g in grids)

    row_info = [
        ("obs_identity",          "Observed weighted identity",         "YlGn",   0.0, 1.0,
         False, None, None),
        ("delta_weighted_identity", "Δ weighted identity (obs−gt)",     "RdYlGn", None, None,
         True,  -delta_wio_abs_max, delta_wio_abs_max),
        ("obs_survival",          "Observed track survival",            "YlGn",   0.0, 1.0,
         False, None, None),
        ("obs_corr",              "Observed rank correlation",          "YlGn",   0.0, 1.0,
         False, None, None),
        ("delta_corr",            "Δ rank correlation",                 "RdYlGn", None, None,
         True,  -delta_rc_abs_max, delta_rc_abs_max),
    ]

    fig, axes = plt.subplots(5, n_grids, figsize=(7 * n_grids, 27))
    box = BOX_SIZE
    fig.suptitle(
        f"Error parameter sweep  —  {N_RUNS_PER_POINT} runs/point  |  "
        f"{box[0]:.0f}×{box[1]:.0f}×{box[2]:.0f} box  |  "
        f"k={K_NEIGHBOURS}  |  cells~N({N_MEAN},{N_STD})",
        fontsize=12,
    )

    for col, (label_a, label_b, grid_name, g) in enumerate(grids):
        a_vals = g["a_range"]
        b_vals = g["b_range"]

        for row, (key, title, cmap, vmin, vmax, is_delta, shared_vmin, shared_vmax) in enumerate(row_info):
            ax = axes[row, col]
            data = g[key]

            vmin_ = shared_vmin if shared_vmin is not None else vmin
            vmax_ = shared_vmax if shared_vmax is not None else vmax
            fmt   = "{:+.2f}" if is_delta else "{:.2f}"

            im = ax.pcolormesh(
                b_vals, a_vals, data,
                cmap=cmap,
                vmin=vmin_,
                vmax=vmax_,
                shading="nearest",
            )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            if row == 0:
                ax.set_title(f"{grid_name}\n{title}", fontsize=10)
            else:
                ax.set_title(title, fontsize=10)

            ax.set_xlabel(label_b, fontsize=9)
            ax.set_ylabel(label_a, fontsize=9)

            # tick labels at actual parameter values
            ax.set_xticks(b_vals)
            ax.set_yticks(a_vals)
            ax.set_xticklabels([f"{v:.2f}" for v in b_vals], rotation=45,
                               ha="right", fontsize=7)
            ax.set_yticklabels([f"{v:.3f}" for v in a_vals], fontsize=7)

            # annotate every cell
            for i, a in enumerate(a_vals):
                for j, b in enumerate(b_vals):
                    val = data[i, j]
                    bg = plt.get_cmap(cmap)((val - vmin_) / max(vmax_ - vmin_, 1e-9))
                    luminance = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
                    txt_color = "white" if luminance < 0.45 else "black"
                    ax.text(b, a, fmt.format(val), ha="center", va="center",
                            fontsize=8, color=txt_color, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    grids_to_plot = []

    # --- Grid 1: p_miss × lambda_fp (switch=0) ---
    print("\nGrid 1/4: p_miss × lambda_fp  (p_switch=0)")
    g1 = _run_2d_grid(
        a_range=MISS_RANGE,
        b_range=FP_RANGE,
        make_config=lambda a, b: ErrorConfig(p_miss=a, lambda_fp=b, p_switch=0.0,
                                             switch_among_k=SWITCH_K),
        grid_seed=BASE_SEED * 1000,
        label_a="p_miss",
        label_b="lambda_fp",
    )
    np.savez(OUTPUT_DIR / "grid_miss_fp.npz", **g1)
    grids_to_plot.append(("p_miss", "lambda_fp", "miss × fp", g1))

    # --- Grid 2: p_miss × p_switch (fp=0) ---
    print("\nGrid 2/4: p_miss × p_switch  (lambda_fp=0)")
    g2 = _run_2d_grid(
        a_range=MISS_RANGE,
        b_range=SWITCH_RANGE,
        make_config=lambda a, b: ErrorConfig(p_miss=a, lambda_fp=0.0, p_switch=b,
                                             switch_among_k=SWITCH_K),
        grid_seed=BASE_SEED * 2000,
        label_a="p_miss",
        label_b="p_switch",
    )
    np.savez(OUTPUT_DIR / "grid_miss_switch.npz", **g2)
    grids_to_plot.append(("p_miss", "p_switch", "miss × switch", g2))

    # --- Grid 3: lambda_fp × p_switch (miss=0) ---
    print("\nGrid 3/4: lambda_fp × p_switch  (p_miss=0)")
    g3 = _run_2d_grid(
        a_range=FP_RANGE,
        b_range=SWITCH_RANGE,
        make_config=lambda a, b: ErrorConfig(p_miss=0.0, lambda_fp=a, p_switch=b,
                                             switch_among_k=SWITCH_K),
        grid_seed=BASE_SEED * 3000,
        label_a="lambda_fp",
        label_b="p_switch",
    )
    np.savez(OUTPUT_DIR / "grid_fp_switch.npz", **g3)
    grids_to_plot.append(("lambda_fp", "p_switch", "fp × switch", g3))

    # --- Grid 4: p_merge × p_split (miss=0, fp=0, switch=0) ---
    print("\nGrid 4/4: p_merge × p_split  (p_miss=0, lambda_fp=0, p_switch=0)")
    g4 = _run_2d_grid(
        a_range=MERGE_RANGE,
        b_range=SPLIT_RANGE,
        make_config=lambda a, b: ErrorConfig(p_miss=0.0, lambda_fp=0.0, p_switch=0.0,
                                             switch_among_k=SWITCH_K,
                                             p_merge=a, p_split=b,
                                             split_distance=SPLIT_DIST),
        grid_seed=BASE_SEED * 4000,
        label_a="p_merge",
        label_b="p_split",
    )
    np.savez(OUTPUT_DIR / "grid_merge_split.npz", **g4)
    grids_to_plot.append(("p_merge", "p_split", "merge × split", g4))

    # --- heatmaps ---
    out = OUTPUT_DIR / "heatmaps.png"
    _plot_heatmaps(grids_to_plot, out)
    print(f"\nSaved heatmaps to {out}")
    print(f"Grid arrays saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
