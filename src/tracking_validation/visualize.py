from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_3d_snapshots(
    frames: np.ndarray,
    output_dir: str | Path,
    box_size: tuple[float, float, float],
    frame_indices: tuple[int, ...] | None = None,
) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    t = frames.shape[0]
    if frame_indices is None:
        candidates = [0, t // 2, t - 1]
        frame_indices = tuple(dict.fromkeys([idx for idx in candidates if 0 <= idx < t]))

    saved: list[Path] = []
    for idx in frame_indices:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
        pts = frames[idx]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=16, alpha=0.9)
        ax.set_xlim(0.0, box_size[0])
        ax.set_ylim(0.0, box_size[1])
        ax.set_zlim(0.0, box_size[2])
        ax.set_title(f"Centroids at frame {idx}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

        path = out / f"snapshot_frame_{idx}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        saved.append(path)

    return saved


def plot_trajectory_projections(frames: np.ndarray, output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    first = frames[0]
    last = frames[-1]

    axes[0].scatter(first[:, 0], first[:, 1], s=12, alpha=0.55, label="t0")
    axes[0].scatter(last[:, 0], last[:, 1], s=12, alpha=0.55, label="t_end")
    axes[0].set_title("XY projection")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].legend(loc="best")

    axes[1].scatter(first[:, 0], first[:, 2], s=12, alpha=0.55, label="t0")
    axes[1].scatter(last[:, 0], last[:, 2], s=12, alpha=0.55, label="t_end")
    axes[1].set_title("XZ projection")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("z")

    axes[2].scatter(first[:, 1], first[:, 2], s=12, alpha=0.55, label="t0")
    axes[2].scatter(last[:, 1], last[:, 2], s=12, alpha=0.55, label="t_end")
    axes[2].set_title("YZ projection")
    axes[2].set_xlabel("y")
    axes[2].set_ylabel("z")

    for ax in axes:
        ax.set_aspect("equal", adjustable="box")

    output = out / "trajectory_projections.png"
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_energy_curve(energies: np.ndarray, output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(energies.shape[0])
    ax.plot(x, energies, marker="o", linewidth=1.5)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Repulsion energy")
    ax.set_title("Soft repulsion energy over time")
    ax.grid(alpha=0.3)

    output = out / "energy_over_time.png"
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def generate_standard_visuals(
    frames: np.ndarray,
    energies: np.ndarray,
    output_dir: str | Path,
    box_size: tuple[float, float, float],
) -> dict[str, Path | list[Path]]:
    snapshots = plot_3d_snapshots(frames=frames, output_dir=output_dir, box_size=box_size)
    projections = plot_trajectory_projections(frames=frames, output_dir=output_dir)
    energy = plot_energy_curve(energies=energies, output_dir=output_dir)
    return {
        "snapshots": snapshots,
        "trajectory_projections": projections,
        "energy_curve": energy,
    }
