from __future__ import annotations

from pathlib import Path

from tracking_validation.presets import StandardRunParams, simulation_box_size
from tracking_validation.runner import run_standard_simulation, save_standard_bundle
from tracking_validation.visualize import generate_standard_visuals


def main() -> None:
    output_dir = Path("outputs/standard_run")
    params = StandardRunParams()
    result, sampled_n = run_standard_simulation(params)
    saved = save_standard_bundle(result=result, params=params, output_dir=output_dir)

    visuals = generate_standard_visuals(
        frames=result.frames,
        energies=result.energies,
        output_dir=output_dir,
        box_size=simulation_box_size(params),
    )

    print(f"sampled_n={sampled_n}")
    print(f"tracks={saved['tracks_csv']}")
    print(f"frames={saved['frames_npy']}")
    print(f"metadata={saved['metadata_json']}")
    print(f"energy_plot={visuals['energy_curve']}")
    print(f"projections={visuals['trajectory_projections']}")
    print(f"snapshots={len(visuals['snapshots'])}")


if __name__ == "__main__":
    main()
