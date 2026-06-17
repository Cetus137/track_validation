from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tracking_validation.visualize import generate_standard_visuals


def main() -> None:
    output_dir = Path("outputs/standard_run")
    frames_path = output_dir / "frames.npy"
    metadata_path = output_dir / "metadata.json"

    frames = np.load(frames_path)
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    energies = np.asarray(metadata.get("energies", []), dtype=float)
    simulation_box_size = float(metadata["result_metadata"].get("simulation_box_size", metadata["standard_params"]["volume_size"]))

    visuals = generate_standard_visuals(
        frames=frames,
        energies=energies,
        output_dir=output_dir,
        box_size=(simulation_box_size, simulation_box_size, simulation_box_size),
    )

    print(f"energy_plot={visuals['energy_curve']}")
    print(f"projections={visuals['trajectory_projections']}")
    print(f"snapshots={len(visuals['snapshots'])}")


if __name__ == "__main__":
    main()
