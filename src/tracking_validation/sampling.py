from __future__ import annotations

import math

import numpy as np
from scipy.spatial import KDTree


def _within_box(points: np.ndarray, box_size: tuple[float, float, float]) -> np.ndarray:
    lower_ok = points >= 0.0
    upper_ok = points <= np.asarray(box_size)
    return np.all(lower_ok & upper_ok, axis=1)


def sample_centroids_poisson_jittered(
    num_cells: int,
    box_size: tuple[float, float, float],
    base_min_distance: float,
    density_alpha: float,
    influence_radius: float,
    jitter_fraction: float,
    oversample_factor: float,
    max_attempts: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample cell centroids via jittered Poisson-disk sampling.

    When density_alpha == 0 (uniform packing) the acceptance test is a simple
    minimum-distance check, done efficiently with a KDTree that is rebuilt
    incrementally.  When density_alpha > 0 the adaptive radius rule is applied
    per candidate (slower, but density_alpha > 0 is only used for small N).
    """
    accepted: list[np.ndarray] = []
    accepted_radii: list[float] = []

    grid_count = max(2, int(math.ceil((num_cells * oversample_factor) ** (1.0 / 3.0))))
    nx, ny, nz = grid_count, grid_count, grid_count
    box = np.asarray(box_size, dtype=float)
    cell = box / np.array([nx, ny, nz], dtype=float)

    gx = (np.arange(nx) + 0.5) * cell[0]
    gy = (np.arange(ny) + 0.5) * cell[1]
    gz = (np.arange(nz) + 0.5) * cell[2]
    lattice    = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)
    jitter     = rng.uniform(-1.0, 1.0, size=lattice.shape) * (jitter_fraction * cell)
    candidates = lattice + jitter
    candidates = candidates[_within_box(candidates, box_size)]
    rng.shuffle(candidates)

    if density_alpha == 0.0:
        # --- fast path: uniform min-distance, use KDTree ---
        # Process all lattice candidates first; rebuild tree periodically.
        rebuild_interval = max(50, num_cells // 20)

        tree: KDTree | None = None

        def _accept_fast(pt: np.ndarray) -> bool:
            nonlocal tree
            if not accepted:
                accepted.append(pt)
                accepted_radii.append(base_min_distance)
                return True
            if tree is not None:
                d, _ = tree.query(pt, k=1)
                if d < base_min_distance:
                    return False
            else:
                acc = np.asarray(accepted)
                if np.any(np.linalg.norm(acc - pt, axis=1) < base_min_distance):
                    return False
            accepted.append(pt)
            accepted_radii.append(base_min_distance)
            if len(accepted) % rebuild_interval == 0:
                tree = KDTree(np.asarray(accepted))
            return True

        for cand in candidates:
            if len(accepted) >= num_cells:
                break
            _accept_fast(cand)

        attempts = 0
        while len(accepted) < num_cells and attempts < max_attempts:
            cand = rng.uniform([0.0, 0.0, 0.0], box)
            _accept_fast(cand)
            attempts += 1

    else:
        # --- original adaptive path (density_alpha > 0, typically small N) ---
        def _adaptive_radius(point, acc_arr):
            if acc_arr.size == 0:
                return base_min_distance
            dists = np.linalg.norm(acc_arr - point, axis=1)
            nearby_count = int(np.sum(dists < influence_radius))
            return base_min_distance * (1.0 + density_alpha * nearby_count)

        def _try_accept(candidate: np.ndarray) -> bool:
            if len(accepted) >= num_cells:
                return False
            if not accepted:
                accepted.append(candidate)
                accepted_radii.append(base_min_distance)
                return True
            acc = np.asarray(accepted)
            dists = np.linalg.norm(acc - candidate, axis=1)
            candidate_radius = _adaptive_radius(candidate, acc)
            pairwise_required = np.maximum(candidate_radius, np.asarray(accepted_radii))
            if np.all(dists >= pairwise_required):
                accepted.append(candidate)
                accepted_radii.append(candidate_radius)
                return True
            return False

        for cand in candidates:
            if len(accepted) >= num_cells:
                break
            _try_accept(cand)

        attempts = 0
        while len(accepted) < num_cells and attempts < max_attempts:
            cand = rng.uniform([0.0, 0.0, 0.0], box)
            _try_accept(cand)
            attempts += 1

    if len(accepted) < num_cells:
        raise RuntimeError(
            f"Could not sample {num_cells} centroids under current spacing constraints "
            f"(got {len(accepted)}); try reducing base_min_distance, density_alpha, "
            f"or increasing box size / max_attempts."
        )

    return np.asarray(accepted, dtype=float), np.asarray(accepted_radii, dtype=float)
