"""Plot distribution of track lengths from a tracking CSV.

Usage:
    python scripts/plot_track_lengths.py
    python scripts/plot_track_lengths.py --input real_data/node1_tracks_nn.csv
    python scripts/plot_track_lengths.py --input real_data/node1_tracks_nn.csv --output outputs/track_lengths.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_INPUT  = Path("real_data/node1_tracks_nn.csv")
DEFAULT_OUTPUT = Path("")  # empty → show interactively


def plot_track_lengths(df: pd.DataFrame, title: str, output: Path) -> None:
    lengths = df.groupby("track_id")["t"].nunique().sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle(title, fontsize=12)

    # histogram
    axes[0].hist(lengths, bins=50, edgecolor="white", linewidth=0.4)
    axes[0].set_xlabel("Track length (frames)")
    axes[0].set_ylabel("Number of tracks")
    axes[0].set_title("Distribution")

    # ECDF
    ecdf = lengths.rank(method="max") / len(lengths)
    axes[1].plot(lengths.values, ecdf.values, lw=1.5)
    axes[1].set_xlabel("Track length (frames)")
    axes[1].set_ylabel("Cumulative fraction")
    axes[1].set_title("ECDF")
    axes[1].grid(True, alpha=0.3)

    stats = (
        f"n={len(lengths):,}  "
        f"median={lengths.median():.0f}  "
        f"mean={lengths.mean():.1f}  "
        f"max={lengths.max()}"
    )
    fig.text(0.5, 0.01, stats, ha="center", fontsize=9, color="dimgray")
    fig.tight_layout(rect=[0, 0.04, 1, 1])

    if output.name:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150)
        print(f"Saved → {output}")
    else:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT),
                        help="Save path (e.g. outputs/track_lengths.png). "
                             "Omit to display interactively.")
    args = parser.parse_args()

    input_path  = Path(args.input)
    output_path = Path(args.output)

    print(f"Reading {input_path} ...")
    df = pd.read_csv(input_path)
    n_tracks = df["track_id"].nunique()
    n_frames = df["t"].nunique()
    print(f"  {len(df):,} rows  {n_tracks:,} tracks  {n_frames} frames")

    plot_track_lengths(df, title=input_path.name, output=output_path)


if __name__ == "__main__":
    main()
