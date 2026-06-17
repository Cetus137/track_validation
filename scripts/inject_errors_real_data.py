"""Inject synthetic tracking errors into a real tracking CSV.

Applies the same error suite used in simulation validation:
  missed segmentations, merges, splits, false positives, ID switches.

Usage:
    python scripts/inject_errors_real_data.py --input real_data/node1_tracks_nn.csv
    python scripts/inject_errors_real_data.py \\
        --input  real_data/skeleton_tracks_w5.csv \\
        --output outputs/skeleton_tracks_w5_errors.csv \\
        --p-miss 0.05 --lambda-fp 50 --p-switch 0.02 \\
        --p-merge 0.0 --p-split 0.0 --split-distance 5.0 \\
        --switch-k 3 --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tracking_validation.errors import (
    _apply_false_positives,
    _apply_id_switches,
    _apply_merges,
    _apply_splits,
)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_P_MISS        = 0.05
DEFAULT_LAMBDA_FP     = 0.0
DEFAULT_P_SWITCH      = 0.02
DEFAULT_SWITCH_K      = 3
DEFAULT_P_MERGE       = 0.0
DEFAULT_P_SPLIT       = 0.0
DEFAULT_SPLIT_DIST    = 5.0
DEFAULT_BOX_MARGIN    = 10.0   # added to data extent when inferring box size
# ---------------------------------------------------------------------------


def _apply_missed_segmentations_variable(
    observed: list[dict],
    p_miss: float,
    rng: np.random.Generator,
) -> tuple[list[dict], list[list[int]]]:
    """Drop each detection independently with probability p_miss.

    Works on a list[dict] with variable N per frame (unlike the simulation
    version which requires a dense (T, N, 3) array).
    """
    result: list[dict] = []
    missed_log: list[list[int]] = []

    for frame in observed:
        positions    = frame["positions"]
        true_ids     = frame["true_ids"]
        assigned_ids = frame["assigned_ids"]
        row_indices  = frame.get("row_indices")  # optional: original DataFrame row indices

        n = len(positions)
        keep_mask = rng.random(n) >= p_miss
        kept      = np.where(keep_mask)[0]
        missed    = np.where(~keep_mask)[0].tolist()
        missed_log.append([int(assigned_ids[i]) for i in missed])

        new_frame: dict = {
            "positions":    positions[kept].copy(),
            "true_ids":     true_ids[kept].copy(),
            "assigned_ids": assigned_ids[kept].copy(),
        }
        if row_indices is not None:
            new_frame["row_indices"] = row_indices[kept].copy()
        result.append(new_frame)

    return result, missed_log


def load_csv(path: Path) -> tuple[list[dict], pd.DataFrame, tuple[float, float, float]]:
    """Load a tracking CSV into per-frame dicts.

    Returns
    -------
    observed :
        list[dict], one per frame.  Keys: positions (N,3), true_ids (N,),
        assigned_ids (N,), row_indices (N,) — index into the original df.
    df :
        The full original DataFrame (for carrying extra columns through).
    box_size :
        (x_range, y_range, z_range) inferred from data extents + margin.
    """
    df = pd.read_csv(path)
    required = {"track_id", "t", "x", "y", "z"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}.  Found: {list(df.columns)}")

    box_size = (
        float(df["x"].max() + DEFAULT_BOX_MARGIN),
        float(df["y"].max() + DEFAULT_BOX_MARGIN),
        float(df["z"].max() + DEFAULT_BOX_MARGIN),
    )

    observed: list[dict] = []
    for t in sorted(df["t"].unique()):
        sub = df[df["t"] == t]
        row_idx = sub.index.to_numpy(dtype=int)
        observed.append({
            "positions":    sub[["x", "y", "z"]].to_numpy(dtype=float),
            "true_ids":     sub["track_id"].to_numpy(dtype=int),
            "assigned_ids": sub["track_id"].to_numpy(dtype=int),
            "row_indices":  row_idx,
        })

    return observed, df, box_size


def rebuild_dataframe(
    observed: list[dict],
    frames_t: list[int | float],
    original_df: pd.DataFrame,
    id_offset: int,
) -> pd.DataFrame:
    """Convert list[dict] back to a DataFrame mirroring the input schema.

    - Rows that correspond to original detections carry extra columns unchanged.
    - Synthetic detections (merges, splits, FPs — those with no original row
      index) get NaN for extra columns.
    """
    extra_cols = [c for c in original_df.columns if c not in {"track_id", "t", "x", "y", "z"}]

    rows = []
    for frame_dict, t_val in zip(observed, frames_t):
        positions    = frame_dict["positions"]
        assigned_ids = frame_dict["assigned_ids"]
        row_indices  = frame_dict.get("row_indices")

        for i, (pos, aid) in enumerate(zip(positions, assigned_ids)):
            row: dict = {
                "track_id": int(aid),
                "t":        t_val,
                "x":        float(pos[0]),
                "y":        float(pos[1]),
                "z":        float(pos[2]),
            }
            # carry extra columns if this detection maps to an original row
            if row_indices is not None and i < len(row_indices) and row_indices[i] >= 0:
                orig_row = original_df.loc[row_indices[i]]
                for col in extra_cols:
                    row[col] = orig_row[col]
            else:
                for col in extra_cols:
                    row[col] = float("nan")
            rows.append(row)

    col_order = list(original_df.columns)
    return pd.DataFrame(rows, columns=col_order)


def build_output_stem(input_path: Path, args: argparse.Namespace) -> str:
    parts = [input_path.stem]
    if args.p_miss > 0:
        parts.append(f"pmiss{args.p_miss}")
    if args.lambda_fp > 0:
        parts.append(f"lfp{args.lambda_fp}")
    if args.p_switch > 0:
        parts.append(f"psw{args.p_switch}")
    if args.p_merge > 0:
        parts.append(f"pmrg{args.p_merge}")
    if args.p_split > 0:
        parts.append(f"pspl{args.p_split}")
    parts.append(f"seed{args.seed}")
    return "_".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inject synthetic tracking errors into a real tracking CSV."
    )
    parser.add_argument("--input",  required=True,
                        help="Path to input tracking CSV")
    parser.add_argument("--output", default="",
                        help="Path for corrupted CSV output "
                             "(default: outputs/<stem>_errors_....csv)")
    parser.add_argument("--p-miss",         type=float, default=DEFAULT_P_MISS,
                        help="Per-detection miss probability (default %(default)s)")
    parser.add_argument("--lambda-fp",      type=float, default=DEFAULT_LAMBDA_FP,
                        help="Poisson rate for false positives per frame (default %(default)s)")
    parser.add_argument("--p-switch",       type=float, default=DEFAULT_P_SWITCH,
                        help="Per-detection ID-switch probability (default %(default)s)")
    parser.add_argument("--switch-k",       type=int,   default=DEFAULT_SWITCH_K,
                        help="Switches only among k nearest spatial neighbours (default %(default)s)")
    parser.add_argument("--p-merge",        type=float, default=DEFAULT_P_MERGE,
                        help="Per-detection merge probability (default %(default)s)")
    parser.add_argument("--p-split",        type=float, default=DEFAULT_P_SPLIT,
                        help="Per-detection split probability (default %(default)s)")
    parser.add_argument("--split-distance", type=float, default=DEFAULT_SPLIT_DIST,
                        help="Full separation between split detections (default %(default)s)")
    parser.add_argument("--box-size",       type=float, nargs=3, default=None,
                        metavar=("X", "Y", "Z"),
                        help="Box dimensions for FP placement. "
                             "Inferred from data + margin if omitted.")
    parser.add_argument("--seed",           type=int,   default=42)
    args = parser.parse_args()

    input_path = Path(args.input)

    # --- output paths ---
    stem = build_output_stem(input_path, args)
    if args.output:
        output_csv  = Path(args.output)
        output_log  = output_csv.with_suffix(".error_log.json")
    else:
        out_dir     = Path("outputs")
        output_csv  = out_dir / f"{stem}.csv"
        output_log  = out_dir / f"{stem}.error_log.json"
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # --- load ---
    print(f"Loading {input_path} ...")
    observed, original_df, inferred_box = load_csv(input_path)
    box_size = tuple(args.box_size) if args.box_size else inferred_box
    frames_t = sorted(original_df["t"].unique())
    id_offset = int(original_df["track_id"].max()) + 1

    n_frames     = len(observed)
    total_dets   = sum(len(f["positions"]) for f in observed)
    mean_dets    = total_dets / n_frames
    print(f"  {n_frames} frames  {total_dets:,} total detections  "
          f"mean {mean_dets:.0f}/frame")
    print(f"  Inferred box: {inferred_box[0]:.1f} × {inferred_box[1]:.1f} × {inferred_box[2]:.1f}")
    print(f"  Synthetic IDs start at {id_offset}")

    rng = np.random.default_rng(args.seed)

    # --- error injection pipeline ---
    print("\nApplying errors:")

    # 1. Missed segmentations
    observed, missed_log = _apply_missed_segmentations_variable(
        observed, args.p_miss, rng
    )
    n_missed = sum(len(m) for m in missed_log)
    print(f"  missed segmentations : {n_missed:,}  "
          f"(p_miss={args.p_miss},  expected ~{total_dets * args.p_miss:.0f})")

    # 2. Merges
    observed, merge_log, next_id = _apply_merges(
        observed, args.p_merge, merge_id_start=id_offset, rng=rng
    )
    # _apply_merges drops row_indices for merged rows — mark synthetic rows with -1
    for frame in observed:
        if "row_indices" not in frame:
            frame["row_indices"] = np.full(len(frame["positions"]), -1, dtype=int)
        elif len(frame["row_indices"]) < len(frame["positions"]):
            # pad with -1 for any new synthetic detections appended
            n_new = len(frame["positions"]) - len(frame["row_indices"])
            frame["row_indices"] = np.concatenate(
                [frame["row_indices"], np.full(n_new, -1, dtype=int)]
            )
    n_merges = sum(len(m) for m in merge_log)
    print(f"  merges               : {n_merges:,}  (p_merge={args.p_merge})")

    # 3. Splits
    observed, split_log, next_id = _apply_splits(
        observed, args.p_split, args.split_distance,
        split_id_start=next_id, rng=rng
    )
    for frame in observed:
        if len(frame.get("row_indices", [])) < len(frame["positions"]):
            n_new = len(frame["positions"]) - len(frame.get("row_indices", []))
            frame["row_indices"] = np.concatenate(
                [frame.get("row_indices", np.array([], dtype=int)),
                 np.full(n_new, -1, dtype=int)]
            )
    n_splits = sum(len(s) for s in split_log)
    print(f"  splits               : {n_splits:,}  (p_split={args.p_split})")

    # 4. False positives
    observed, fp_log, _ = _apply_false_positives(
        observed, args.lambda_fp, box_size, fp_id_start=next_id, rng=rng
    )
    for frame in observed:
        if len(frame.get("row_indices", [])) < len(frame["positions"]):
            n_new = len(frame["positions"]) - len(frame.get("row_indices", []))
            frame["row_indices"] = np.concatenate(
                [frame.get("row_indices", np.array([], dtype=int)),
                 np.full(n_new, -1, dtype=int)]
            )
    n_fps = sum(len(f) for f in fp_log)
    print(f"  false positives      : {n_fps:,}  "
          f"(lambda_fp={args.lambda_fp},  expected ~{args.lambda_fp * n_frames:.0f})")

    # 5. ID switches
    observed, switch_log = _apply_id_switches(
        observed, args.p_switch, args.switch_k, rng
    )
    n_switches = sum(len(s) for s in switch_log)
    print(f"  ID switches          : {n_switches:,}  "
          f"(p_switch={args.p_switch})")

    total_after = sum(len(f["positions"]) for f in observed)
    print(f"\n  Detections before: {total_dets:,}  →  after: {total_after:,}  "
          f"(Δ {total_after - total_dets:+,})")

    # --- rebuild DataFrame ---
    out_df = rebuild_dataframe(observed, frames_t, original_df, id_offset)
    out_df.to_csv(output_csv, index=False)
    print(f"\nSaved corrupted CSV  → {output_csv}")

    # --- error log ---
    error_log = {
        "source":        str(input_path),
        "seed":          args.seed,
        "box_size":      list(box_size),
        "config": {
            "p_miss":         args.p_miss,
            "lambda_fp":      args.lambda_fp,
            "p_switch":       args.p_switch,
            "switch_k":       args.switch_k,
            "p_merge":        args.p_merge,
            "p_split":        args.p_split,
            "split_distance": args.split_distance,
        },
        "summary": {
            "n_missed":   n_missed,
            "n_merges":   n_merges,
            "n_splits":   n_splits,
            "n_fps":      n_fps,
            "n_switches": n_switches,
        },
        "missed": [
            {"frame": fi, "assigned_id": aid}
            for fi, frame_missed in enumerate(missed_log)
            for aid in frame_missed
        ],
        "merges":          [ev for frame_evs in merge_log  for ev in frame_evs],
        "splits":          [ev for frame_evs in split_log  for ev in frame_evs],
        "false_positives": [fp for frame_fps in fp_log     for fp in frame_fps],
        "switches":        [sw for frame_sws in switch_log for sw in frame_sws],
    }
    with output_log.open("w") as f:
        json.dump(error_log, f, indent=2)
    print(f"Saved error log JSON → {output_log}")


if __name__ == "__main__":
    main()
