from __future__ import annotations

from pathlib import Path

from tracking_validation import SimulationConfig, simulate_sequence
from tracking_validation.io import export_frames_npy, export_metadata_json, export_tracks_csv
from tracking_validation.visualize import generate_standard_visuals


def main() -> None:
    output_dir = Path("outputs/two_timepoint_run")

    config = SimulationConfig(
        num_cells=23,
        num_timepoints=2,
        seed=7,
        box_size=(128.0, 128.0, 128.0),
    )

    result = simulate_sequence(config)

    tracks_path = export_tracks_csv(
        result.frames,
        result.speeds,
        result.persistence,
        output_dir / "tracks.csv",
        frame_speeds=result.frame_speeds,
    )
    frames_path = export_frames_npy(result.frames, output_dir / "frames.npy")
    metadata_path = export_metadata_json(result.metadata, output_dir / "metadata.json")

    visuals = generate_standard_visuals(
        frames=result.frames,
        energies=result.energies,
        output_dir=output_dir,
        box_size=config.box_size,
    )

    print(f"tracks={tracks_path}")
    print(f"frames={frames_path}")
    print(f"metadata={metadata_path}")
    print(f"energy_plot={visuals['energy_curve']}")
    print(f"projections={visuals['trajectory_projections']}")
    print(f"snapshots={[str(p) for p in visuals['snapshots']]}")
    print(f"energies={result.energies.tolist()}")


if __name__ == "__main__":
    main()
