from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from .io import export_frames_npy, export_metadata_json, export_tracks_csv
from .presets import StandardRunParams, build_standard_config, core_box_size, simulation_box_size
from .simulator import SimulationResult, simulate_sequence


def sample_num_cells(params: StandardRunParams, rng: np.random.Generator) -> int:
    if params.n_std <= 0:
        value = float(params.n_mean)
    else:
        value = float(rng.normal(params.n_mean, params.n_std))

    sampled = int(round(value))
    return max(1, sampled)


def run_standard_simulation(params: StandardRunParams) -> tuple[SimulationResult, int]:
    rng = np.random.default_rng(params.seed)
    sampled_cells = sample_num_cells(params, rng)
    config = build_standard_config(params, num_cells=sampled_cells)
    result = simulate_sequence(config)

    sim_side = simulation_box_size(params)[0]
    core_side = core_box_size(params)[0]
    core_min = params.border_margin
    core_max = params.border_margin + core_side

    result.metadata.update(
        {
            "sampled_num_cells": sampled_cells,
            "volume_size": params.volume_size,
            "border_margin": params.border_margin,
            "simulation_box_size": sim_side,
            "important_volume_bounds": [core_min, core_max],
            "n_reference_p2_5": params.n_min,
            "n_reference_p97_5": params.n_max,
        }
    )
    return result, sampled_cells


def save_standard_bundle(
    result: SimulationResult,
    params: StandardRunParams,
    output_dir: str | Path,
) -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tracks_path = export_tracks_csv(
        result.frames,
        result.speeds,
        result.persistence,
        out / "tracks.csv",
        frame_speeds=result.frame_speeds,
    )
    frames_path = export_frames_npy(result.frames, out / "frames.npy")

    metadata = {
        "standard_params": asdict(params),
        "result_metadata": result.metadata,
        "energies": [float(x) for x in result.energies],
    }
    metadata_path = export_metadata_json(metadata, out / "metadata.json")

    return {
        "tracks_csv": tracks_path,
        "frames_npy": frames_path,
        "metadata_json": metadata_path,
    }
