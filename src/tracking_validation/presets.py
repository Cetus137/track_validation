from __future__ import annotations

from dataclasses import dataclass

from .config import ConstraintConfig, MotionConfig, SamplingConfig, SimulationConfig


@dataclass(slots=True)
class StandardRunParams:
    volume_size: float = 256.0
    border_margin: float = 10.0
    max_attempts: int = 50
    n_mean: float = 25.97
    n_std: float = 7.57
    n_min: int = 15  # reference lower percentile bound for n (not hard clipping)
    n_max: int = 41  # reference upper percentile bound for n (not hard clipping)
    min_distance: float = 25.61
    num_timepoints: int = 3
    seed: int | None = None


def core_box_size(params: StandardRunParams) -> tuple[float, float, float]:
    side = params.volume_size
    return (side, side, side)


def simulation_box_size(params: StandardRunParams) -> tuple[float, float, float]:
    side = params.volume_size + 2.0 * params.border_margin
    return (side, side, side)


def build_standard_config(params: StandardRunParams, num_cells: int) -> SimulationConfig:
    return SimulationConfig(
        num_cells=num_cells,
        num_timepoints=params.num_timepoints,
        seed=params.seed,
        box_size=simulation_box_size(params),
        sampling=SamplingConfig(
            base_min_distance=params.min_distance,
            max_attempts=params.max_attempts,
        ),
        motion=MotionConfig(),
        constraints=ConstraintConfig(min_distance=params.min_distance),
    )
