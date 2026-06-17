"""Illustrative plot: one focal cell and its ranked neighbours at t=0 and t=1.

Shows how neighbour identity and rank order change between timepoints.
Edit FOCAL_CELL and K at the top.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tracking_validation import SimulationConfig, simulate_sequence
from tracking_validation.config import MotionConfig

# ---------------------------------------------------------------------------
FOCAL_CELL   = 3   # None = auto-select most illustrative cell; or set an int
K            = 5      # neighbours to show
SEED         = 7
OUTPUT_PATH  = Path("outputs/single_cell_neighbours.png")

MOTION = MotionConfig(speed_mean=10.0, speed_std=2.5, speed_step_std=0.15,
                      dt=1.0, persistence_alpha=6.0, persistence_beta=2.0,
                      directional_noise=0.1)
# ---------------------------------------------------------------------------

COLOURS = ["#E63946", "#F4A261", "#2A9D8F", "#457B9D", "#6A4C93"]  # rank 1–5


def _ranked_neighbours(positions: np.ndarray, focal: int, k: int) -> np.ndarray:
    """Return indices of k nearest neighbours of `focal`, sorted by distance."""
    diffs = positions - positions[focal]
    dists = np.linalg.norm(diffs, axis=1)
    dists[focal] = np.inf
    return np.argsort(dists)[:k]


def _spearman(x: list, y: list) -> float:
    n = len(x)
    if n < 2:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    d = rx - ry
    return float(1.0 - 6.0 * np.sum(d**2) / (n * (n**2 - 1)))


def _find_interesting_cell(frames: np.ndarray, k: int) -> int:
    """Return the cell index whose rank correlation is closest to 0.5 (most illustrative)."""
    pos0, pos1 = frames[0], frames[1]
    n = pos0.shape[0]
    best_cell, best_dist = 0, float("inf")
    for c in range(n):
        nb0 = _ranked_neighbours(pos0, c, k)
        nb1 = _ranked_neighbours(pos1, c, k)
        shared = list(set(nb0.tolist()) & set(nb1.tolist()))
        if len(shared) < 2:
            continue
        p0 = [nb0.tolist().index(s) for s in shared]
        p1 = [nb1.tolist().index(s) for s in shared]
        rho = _spearman(p0, p1)
        if not np.isnan(rho) and abs(rho - 0.5) < best_dist:
            best_dist = abs(rho - 0.5)
            best_cell = c
    return best_cell


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    config = SimulationConfig(
        num_cells=23, num_timepoints=2, seed=SEED,
        box_size=(128.0, 128.0, 128.0), motion=MOTION,
    )
    result = simulate_sequence(config)
    pos0, pos1 = result.frames[0], result.frames[1]

    focal = FOCAL_CELL if FOCAL_CELL is not None else _find_interesting_cell(result.frames, K)

    nb0 = _ranked_neighbours(pos0, focal, K)
    nb1 = _ranked_neighbours(pos1, focal, K)
    dists0 = np.linalg.norm(pos0[nb0] - pos0[focal], axis=1)
    dists1 = np.linalg.norm(pos1[nb1] - pos1[focal], axis=1)

    shared = list(set(nb0.tolist()) & set(nb1.tolist()))
    lost   = [c for c in nb0 if c not in nb1]   # in t0 but not t1
    gained = [c for c in nb1 if c not in nb0]   # in t1 but not t0

    pos_in_t0 = [nb0.tolist().index(s) for s in shared]
    pos_in_t1 = [nb1.tolist().index(s) for s in shared]
    rho = _spearman(pos_in_t0, pos_in_t1) if len(shared) >= 2 else float("nan")
    identity_overlap = len(shared) / K

    # assign a consistent colour per shared neighbour
    shared_colours = {c: COLOURS[i % len(COLOURS)] for i, c in enumerate(sorted(shared))}

    # -----------------------------------------------------------------------
    # Figure: 1×2
    #   Left  — bump chart: rank at t=0 (left spine) vs rank at t=1 (right spine)
    #   Right — scatter: rank at t=0 vs rank at t=1 for shared neighbours
    # -----------------------------------------------------------------------
    fig, (ax_bump, ax_scatter) = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle(
        f"Cell {focal}  —  k={K} neighbours  |  "
        f"Identity overlap: {identity_overlap:.2f}  |  "
        f"Rank correlation (Spearman ρ): {rho:+.3f}",
        fontsize=11,
    )

    # --- LEFT: bump chart ---------------------------------------------------
    ranks = list(range(1, K + 1))
    ax_bump.set_xlim(-0.5, 1.5)
    ax_bump.set_ylim(K + 0.5, 0.5)   # rank 1 at top
    ax_bump.set_xticks([0, 1])
    ax_bump.set_xticklabels(["t = 0", "t = 1"], fontsize=11)
    ax_bump.set_yticks(ranks)
    ax_bump.set_yticklabels([f"Rank {r}" for r in ranks], fontsize=9)
    ax_bump.set_title("Neighbour rank order", fontsize=10)
    ax_bump.spines[["top", "right", "bottom"]].set_visible(False)
    ax_bump.xaxis.set_tick_params(length=0)

    # draw rank spines
    ax_bump.axvline(0, color="gray", linewidth=1.0, alpha=0.4)
    ax_bump.axvline(1, color="gray", linewidth=1.0, alpha=0.4)

    # shared neighbours — coloured lines connecting their ranks
    for cell in shared:
        r0 = nb0.tolist().index(cell) + 1
        r1 = nb1.tolist().index(cell) + 1
        col = shared_colours[cell]
        ax_bump.plot([0, 1], [r0, r1], color=col, linewidth=2.5, solid_capstyle="round",
                     zorder=3)
        ax_bump.scatter([0, 1], [r0, r1], s=120, color=col, zorder=4)
        ax_bump.text(-0.08, r0, f"c{cell}  ({dists0[r0-1]:.1f})",
                     ha="right", va="center", fontsize=8.5, color=col)
        ax_bump.text(1.08, r1, f"c{cell}  ({dists1[r1-1]:.1f})",
                     ha="left", va="center", fontsize=8.5, color=col)

    # lost neighbours — grey, only on left spine
    for cell in lost:
        r0 = nb0.tolist().index(cell) + 1
        ax_bump.scatter([0], [r0], s=120, color="#AAAAAA", zorder=4)
        ax_bump.text(-0.08, r0, f"c{cell}  ({dists0[r0-1]:.1f})",
                     ha="right", va="center", fontsize=8.5, color="#888888")
        ax_bump.plot([0, 1], [r0, K + 0.9], color="#AAAAAA", linewidth=1.2,
                     linestyle="--", alpha=0.5, zorder=2)
        ax_bump.text(1.08, K + 0.9, "lost", ha="left", va="center",
                     fontsize=8, color="#888888", style="italic")

    # gained neighbours — grey, only on right spine
    for cell in gained:
        r1 = nb1.tolist().index(cell) + 1
        ax_bump.scatter([1], [r1], s=120, color="#AAAAAA", zorder=4)
        ax_bump.text(1.08, r1, f"c{cell}  ({dists1[r1-1]:.1f})",
                     ha="left", va="center", fontsize=8.5, color="#888888")
        ax_bump.plot([0, 1], [0.1, r1], color="#AAAAAA", linewidth=1.2,
                     linestyle="--", alpha=0.5, zorder=2)
        ax_bump.text(-0.08, 0.1, "new", ha="right", va="center",
                     fontsize=8, color="#888888", style="italic")

    # --- RIGHT: scatter rank_t0 vs rank_t1 ----------------------------------
    ax_scatter.set_xlim(0.5, K + 0.5)
    ax_scatter.set_ylim(0.5, K + 0.5)
    ax_scatter.set_xlabel("Rank at t = 0", fontsize=10)
    ax_scatter.set_ylabel("Rank at t = 1", fontsize=10)
    ax_scatter.set_title("Rank at t=0 vs t=1\n(shared neighbours only)", fontsize=10)
    ax_scatter.set_xticks(ranks); ax_scatter.set_yticks(ranks)
    ax_scatter.set_aspect("equal")

    # perfect correlation diagonal
    ax_scatter.plot([0.5, K + 0.5], [0.5, K + 0.5], color="gray", linewidth=1.0,
                    linestyle="--", label="perfect correlation", zorder=1)

    for cell in shared:
        r0 = nb0.tolist().index(cell) + 1
        r1 = nb1.tolist().index(cell) + 1
        col = shared_colours[cell]
        ax_scatter.scatter(r0, r1, s=160, color=col, zorder=3)
        ax_scatter.text(r0 + 0.08, r1 + 0.08, f"c{cell}", fontsize=8.5,
                        color=col, fontweight="bold")

    ax_scatter.text(0.97, 0.05, f"ρ = {rho:+.3f}\n(shared n={len(shared)})",
                    transform=ax_scatter.transAxes, ha="right", va="bottom",
                    fontsize=10, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.9))
    ax_scatter.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT_PATH}")
    print(f"  Focal cell       : {focal}")
    print(f"  Identity overlap : {identity_overlap:.2f}")
    print(f"  Rank correlation : {rho:+.3f}")
    print(f"  t=0 neighbours   : {nb0.tolist()}")
    print(f"  t=1 neighbours   : {nb1.tolist()}")
    print(f"  Shared           : {sorted(shared)}")
    print(f"  Lost             : {lost}")
    print(f"  Gained           : {gained}")


if __name__ == "__main__":
    main()
