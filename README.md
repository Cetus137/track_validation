# tracking_validation

Simulation toolkit for 3D cell centroid tracking with:

1. Jittered Poisson-style initialization for realistic cell centers.
2. Per-cell motion parameters (speed + persistence) drawn from distributions.
3. Soft minimum-distance constraints during frame updates.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
tracking-sim run --num-cells 100 --num-timepoints 3 --seed 7 --output tracks.csv
tracking-sim run-standard --output-dir outputs/standard_run --seed 7
pytest -q
```

## Model summary

- **Sampling**: candidates are generated from a jittered 3D lattice, then accepted via an adaptive Poisson-disk rule.
- **Adaptive spacing**: each accepted point has a local radius that grows with nearby density inside an influence radius.
- **Motion**: correlated random walk, where each cell has a sampled mean speed and persistence at initialization, then frame-wise speed draws from a Gaussian around that cell-specific mean.
- **Constraint**: after motion updates, an iterative soft repulsion pass applies energy when pair distances drop below `min_distance` (repulsion onset radius, not a hard cap).

## CLI

```bash
tracking-sim run --num-cells 100 --num-timepoints 3 --box-size 100 100 100 --output tracks.csv
tracking-sim run-standard --output-dir outputs/standard_run
```

CSV output columns:

- `frame`
- `cell_id`
- `x`, `y`, `z`
- `speed`
- `persistence`

## Standard parameter run (requested preset)

The `run-standard` command and scripts use:

- `volume_size = 256`
- `border_margin = 10` (outer padding)
- `max_attempts = 50`
- `n_mean = 25.97`, `n_std = 7.57`, reference 95% range `n_min = 15`, `n_max = 41`
- `min_distance = 25.61`

For each run, `num_cells` is sampled from a Gaussian using `n_mean` and `n_std` (no hard clipping to `n_min`/`n_max`). The `n_min`/`n_max` values are treated as reference percentile bounds. Simulation runs in a padded box `(256 + 2*margin)^3`, so with margin `10` boundaries are at `[0, 276]` and the important 256-volume is the central region `[10, 266]` per axis.

## Scripts

Run and save bundle + visuals:

```bash
python scripts/run_standard_simulation.py
```

Regenerate visuals from saved outputs:

```bash
python scripts/visualize_saved_results.py
```

The standard output folder contains:

- `tracks.csv`
- `frames.npy`
- `metadata.json`
- `snapshot_frame_*.png`
- `trajectory_projections.png`
- `energy_over_time.png`
