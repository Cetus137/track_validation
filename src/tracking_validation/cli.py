from __future__ import annotations

import argparse
from pathlib import Path

from .config import ConstraintConfig, MotionConfig, SamplingConfig, SimulationConfig
from .io import export_tracks_csv
from .presets import StandardRunParams, simulation_box_size
from .runner import run_standard_simulation, save_standard_bundle
from .simulator import simulate_sequence
from .visualize import generate_standard_visuals


def _run(args: argparse.Namespace) -> None:
    config = SimulationConfig(
        num_cells=args.num_cells,
        num_timepoints=args.num_timepoints,
        seed=args.seed,
        box_size=tuple(args.box_size),
        sampling=SamplingConfig(base_min_distance=args.min_distance),
        motion=MotionConfig(),
        constraints=ConstraintConfig(min_distance=args.min_distance),
    )

    result = simulate_sequence(config)
    path = export_tracks_csv(
        result.frames,
        result.speeds,
        result.persistence,
        Path(args.output),
        frame_speeds=result.frame_speeds,
    )
    print(f"Saved {result.frames.shape[0]} frames x {result.frames.shape[1]} cells to {path}")
    print(f"Constraint energies by frame: {result.energies.tolist()}")


def _run_standard(args: argparse.Namespace) -> None:
    params = StandardRunParams(
        volume_size=args.volume_size,
        border_margin=args.border_margin,
        max_attempts=args.max_attempts,
        n_mean=args.n_mean,
        n_std=args.n_std,
        n_min=args.n_min,
        n_max=args.n_max,
        min_distance=args.min_distance,
        num_timepoints=args.num_timepoints,
        seed=args.seed,
    )

    result, sampled_n = run_standard_simulation(params)
    saved = save_standard_bundle(result=result, params=params, output_dir=Path(args.output_dir))
    box = simulation_box_size(params)
    visuals = generate_standard_visuals(
        frames=result.frames,
        energies=result.energies,
        output_dir=Path(args.output_dir),
        box_size=box,
    )

    print(f"Sampled num_cells: {sampled_n}")
    print(f"Saved tracks: {saved['tracks_csv']}")
    print(f"Saved frames: {saved['frames_npy']}")
    print(f"Saved metadata: {saved['metadata_json']}")
    print(f"Saved energy plot: {visuals['energy_curve']}")
    print(f"Saved projection plot: {visuals['trajectory_projections']}")
    print(f"Saved snapshots: {len(visuals['snapshots'])} files")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="3D centroid tracking simulator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a custom simulation")
    run_parser.add_argument("--output", default="tracks.csv", help="Output CSV path")
    run_parser.add_argument("--num-cells", type=int, default=100)
    run_parser.add_argument("--num-timepoints", type=int, default=3)
    run_parser.add_argument("--seed", type=int, default=7)
    run_parser.add_argument("--box-size", type=float, nargs=3, default=(100.0, 100.0, 100.0))
    run_parser.add_argument("--min-distance", type=float, default=4.0)
    run_parser.set_defaults(handler=_run)

    std_parser = subparsers.add_parser("run-standard", help="Run the standard parameter preset")
    std_parser.add_argument("--output-dir", default="outputs/standard_run", help="Output directory")
    std_parser.add_argument("--seed", type=int, default=7)
    std_parser.add_argument("--volume-size", type=float, default=256.0)
    std_parser.add_argument("--border-margin", type=float, default=10.0)
    std_parser.add_argument("--max-attempts", type=int, default=50)
    std_parser.add_argument("--n-mean", type=float, default=25.97)
    std_parser.add_argument("--n-std", type=float, default=7.57)
    std_parser.add_argument("--n-min", type=int, default=15)
    std_parser.add_argument("--n-max", type=int, default=41)
    std_parser.add_argument("--min-distance", type=float, default=25.61)
    std_parser.add_argument("--num-timepoints", type=int, default=3)
    std_parser.set_defaults(handler=_run_standard)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if getattr(args, "num_cells", 2) < 2:
        parser.error("--num-cells must be >= 2")
    if getattr(args, "num_timepoints", 2) < 2:
        parser.error("--num-timepoints must be >= 2")
    if getattr(args, "min_distance", 0.01) <= 0:
        parser.error("--min-distance must be > 0")
    if getattr(args, "volume_size", 1.0) <= 0:
        parser.error("--volume-size must be > 0")
    if getattr(args, "border_margin", 0.0) < 0:
        parser.error("--border-margin must be >= 0")
    if getattr(args, "max_attempts", 1) < 1:
        parser.error("--max-attempts must be >= 1")
    if getattr(args, "n_std", 0.0) < 0:
        parser.error("--n-std must be >= 0")
    if getattr(args, "n_min", 1) < 1:
        parser.error("--n-min must be >= 1")
    if getattr(args, "n_max", 1) < 1:
        parser.error("--n-max must be >= 1")

    args.handler(args)


if __name__ == "__main__":
    main()
