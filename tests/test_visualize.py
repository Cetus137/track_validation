import numpy as np

from tracking_validation.visualize import generate_standard_visuals


def test_generate_standard_visuals_creates_files(tmp_path) -> None:
    rng = np.random.default_rng(21)
    frames = rng.uniform(0.0, 256.0, size=(3, 20, 3))
    energies = np.array([100.0, 70.0, 60.0])

    outputs = generate_standard_visuals(
        frames=frames,
        energies=energies,
        output_dir=tmp_path,
        box_size=(256.0, 256.0, 256.0),
    )

    assert outputs["energy_curve"].exists()
    assert outputs["trajectory_projections"].exists()
    assert len(outputs["snapshots"]) >= 2
    assert all(path.exists() for path in outputs["snapshots"])
