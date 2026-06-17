import numpy as np

from tracking_validation.presets import StandardRunParams
from tracking_validation.runner import run_standard_simulation, sample_num_cells


def test_sample_num_cells_has_spread_around_mean() -> None:
    params = StandardRunParams(seed=12)
    rng = np.random.default_rng(12)
    values = np.array([sample_num_cells(params, rng) for _ in range(2000)], dtype=float)
    q025 = float(np.quantile(values, 0.025))
    q975 = float(np.quantile(values, 0.975))
    assert q025 < params.n_mean < q975
    assert q975 > q025


def test_sample_num_cells_not_hard_clipped_to_reference_range() -> None:
    params = StandardRunParams(seed=14)
    rng = np.random.default_rng(14)
    values = np.array([sample_num_cells(params, rng) for _ in range(3000)], dtype=float)
    assert np.any(values < params.n_min) or np.any(values > params.n_max)


def test_standard_simulation_respects_border_margin() -> None:
    params = StandardRunParams(seed=13, num_timepoints=3)
    result, sampled = run_standard_simulation(params)
    assert sampled >= 1

    low = 0.0
    high = params.volume_size + 2.0 * params.border_margin
    assert np.all(result.frames >= low)
    assert np.all(result.frames <= high)

    assert result.metadata["important_volume_bounds"] == [
        params.border_margin,
        params.border_margin + params.volume_size,
    ]
