"""Export skeleton_tracks.csv to TrackMate XML format.

TrackMate can open this directly via  Plugins > TrackMate > Load.

Usage:
    python scripts/export_trackmate_xml.py
    python scripts/export_trackmate_xml.py --input path/to/tracks.csv --output out.xml
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
DEFAULT_INPUT  = Path("real_data/skeleton_tracks.csv")
DEFAULT_OUTPUT = Path("outputs/trackmate_export.xml")
DEFAULT_IMAGE  = Path("")   # set to your image path, e.g. Path("real_data/my_stack.tif")
RADIUS         = 5.0   # spot radius in pixels — adjust to match your data
QUALITY        = 1.0   # default quality score when not using 'confidence'
# Set USE_CONFIDENCE=True to use the 'confidence' column as QUALITY
USE_CONFIDENCE = True
# ---------------------------------------------------------------------------


def build_trackmate_xml(df: pd.DataFrame, image_path: Path = Path("")) -> ET.Element:
    # Assign a globally unique integer spot ID to every row
    df = df.copy().reset_index(drop=True)
    df["_spot_id"] = df.index

    root = ET.Element("TrackMate", version="7.0.0")
    ET.SubElement(root, "Log").text = "Exported from skeleton_tracks.csv"

    model = ET.SubElement(root, "Model", spatialunits="pixel", timeunits="frame")

    # ---- FeatureDeclarations -----------------------------------------------
    fd = ET.SubElement(model, "FeatureDeclarations")

    spot_features = [
        ("QUALITY",    "Quality",    "Quality",    "QUALITY",   "false"),
        ("POSITION_X", "X",          "X",          "POSITION",  "false"),
        ("POSITION_Y", "Y",          "Y",          "POSITION",  "false"),
        ("POSITION_Z", "Z",          "Z",          "POSITION",  "false"),
        ("POSITION_T", "T",          "T",          "TIME",      "false"),
        ("FRAME",      "Frame",      "Frame",      "NONE",      "true"),
        ("RADIUS",     "Radius",     "R",          "LENGTH",    "false"),
        ("VISIBILITY", "Visibility", "Visibility", "NONE",      "true"),
    ]
    sf = ET.SubElement(fd, "SpotFeatures")
    for feat, name, short, dim, isint in spot_features:
        ET.SubElement(sf, "Feature", feature=feat, name=name,
                      shortname=short, dimension=dim, isint=isint)

    edge_features = [
        ("SPOT_SOURCE_ID", "Source spot ID", "Source ID", "NONE",     "true"),
        ("SPOT_TARGET_ID", "Target spot ID", "Target ID", "NONE",     "true"),
        ("LINK_COST",      "Link cost",      "Cost",      "COST",     "false"),
        ("VELOCITY",       "Velocity",       "V",         "VELOCITY", "false"),
        ("DISPLACEMENT",   "Displacement",   "D",         "LENGTH",   "false"),
    ]
    ef = ET.SubElement(fd, "EdgeFeatures")
    for feat, name, short, dim, isint in edge_features:
        ET.SubElement(ef, "Feature", feature=feat, name=name,
                      shortname=short, dimension=dim, isint=isint)

    track_features = [
        ("TRACK_ID",       "Track ID",            "Track ID", "NONE", "true"),
        ("NUMBER_SPOTS",   "Number of spots",     "N spots",  "NONE", "true"),
        ("TRACK_DURATION", "Track duration",      "Duration", "TIME", "false"),
        ("TRACK_START",    "Track start",         "T start",  "TIME", "false"),
        ("TRACK_STOP",     "Track stop",          "T stop",   "TIME", "false"),
    ]
    tf = ET.SubElement(fd, "TrackFeatures")
    for feat, name, short, dim, isint in track_features:
        ET.SubElement(tf, "Feature", feature=feat, name=name,
                      shortname=short, dimension=dim, isint=isint)

    # ---- AllSpots ----------------------------------------------------------
    all_spots = ET.SubElement(model, "AllSpots", nspots=str(len(df)))
    for frame, group in df.groupby("t"):
        sif = ET.SubElement(all_spots, "SpotsInFrame", frame=str(int(frame)))
        for _, row in group.iterrows():
            quality = float(row["confidence"]) if USE_CONFIDENCE and "confidence" in df.columns else QUALITY
            ET.SubElement(sif, "Spot",
                ID=str(int(row["_spot_id"])),
                name=f"ID{int(row['_spot_id'])}",
                QUALITY=f"{quality:.6f}",
                POSITION_X=f"{float(row['x']):.4f}",
                POSITION_Y=f"{float(row['y']):.4f}",
                POSITION_Z=f"{float(row['z']):.4f}",
                POSITION_T=f"{float(row['t']):.4f}",
                FRAME=str(int(row["t"])),
                RADIUS=f"{RADIUS:.4f}",
                VISIBILITY="1",
            )

    # ---- AllTracks ---------------------------------------------------------
    all_tracks = ET.SubElement(model, "AllTracks")
    filtered_tracks = ET.SubElement(model, "FilteredTracks")

    track_index = 0
    for track_id, tdf in df.groupby("track_id"):
        tdf = tdf.sort_values("t").reset_index(drop=True)
        n_spots = len(tdf)
        t_start = float(tdf["t"].min())
        t_stop  = float(tdf["t"].max())

        track_elem = ET.SubElement(all_tracks, "Track",
            name=f"Track_{track_id}",
            TRACK_ID=str(int(track_id)),
            TRACK_INDEX=str(track_index),
            NUMBER_SPOTS=str(n_spots),
            NUMBER_GAPS="0",
            NUMBER_SPLITS="0",
            NUMBER_MERGES="0",
            TRACK_DURATION=f"{t_stop - t_start:.4f}",
            TRACK_START=f"{t_start:.4f}",
            TRACK_STOP=f"{t_stop:.4f}",
        )

        for i in range(len(tdf) - 1):
            src = tdf.iloc[i]
            dst = tdf.iloc[i + 1]
            dx = float(dst["x"]) - float(src["x"])
            dy = float(dst["y"]) - float(src["y"])
            dz = float(dst["z"]) - float(src["z"])
            disp = (dx**2 + dy**2 + dz**2) ** 0.5
            dt   = float(dst["t"]) - float(src["t"])
            vel  = disp / dt if dt > 0 else 0.0
            ET.SubElement(track_elem, "Edge",
                SPOT_SOURCE_ID=str(int(src["_spot_id"])),
                SPOT_TARGET_ID=str(int(dst["_spot_id"])),
                LINK_COST="1.0",
                VELOCITY=f"{vel:.6f}",
                DISPLACEMENT=f"{disp:.6f}",
            )

        ET.SubElement(filtered_tracks, "TrackID", TRACK_ID=str(int(track_id)))
        track_index += 1

    # ---- Settings (TrackMate will NPE without InitialSpotFilter + stubs) ---
    settings = ET.SubElement(root, "Settings")

    img_filename = image_path.name if image_path.name else ""
    img_folder   = str(image_path.parent) if image_path.name else ""
    ET.SubElement(settings, "ImageData",
        filename=img_filename,
        folder=img_folder,
        width=str(int(df["x"].max()) + 1),
        height=str(int(df["y"].max()) + 1),
        nslices=str(int(df["z"].max()) + 1),
        nframes=str(int(df["t"].max()) + 1),
        pixelwidth="1.0", pixelheight="1.0", voxeldepth="1.0",
        timeinterval="1.0",
    )
    # Detector stub — required before InitialSpotFilter
    ET.SubElement(settings, "DetectorSettings", DETECTOR_NAME="MANUAL_DETECTOR_FACTORY")
    # InitialSpotFilter — getInitialFilter() NPEs if this element is absent
    ET.SubElement(settings, "InitialSpotFilter",
        feature="QUALITY", value="0.0", isabove="true")
    # Empty filter collections
    ET.SubElement(settings, "SpotFilterCollection")
    ET.SubElement(settings, "TrackFilterCollection")
    # Tracker stub
    ET.SubElement(settings, "TrackerSettings", TRACKER_NAME="MANUAL_TRACKER")
    # Analyzer stubs — TrackMate warns if these are absent
    analyzers = ET.SubElement(settings, "AnalyzerCollection")
    ET.SubElement(analyzers, "SpotAnalyzers")
    ET.SubElement(analyzers, "EdgeAnalyzers")
    ET.SubElement(analyzers, "TrackAnalyzers")

    # GUI / display elements — TrackMate falls back to defaults if absent,
    # but adding them suppresses the warnings
    ET.SubElement(root, "GUIState", state="ConfigureViews")
    ET.SubElement(root, "DisplaySettings").text = "{}"

    return root


def indent(elem: ET.Element, level: int = 0) -> None:
    """Add pretty-print indentation in-place (Python < 3.9 compat)."""
    pad = "\n" + "  " * level
    if len(elem):
        elem.text = pad + "  "
        for child in elem:
            indent(child, level + 1)
        child.tail = pad  # type: ignore[possibly-undefined]
    else:
        elem.text = elem.text or ""
    elem.tail = pad if level else "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--image",  default=str(DEFAULT_IMAGE),
                        help="Path to the source image (e.g. my_stack.tif). "
                             "TrackMate uses this to open the backdrop image.")
    args = parser.parse_args()

    input_path  = Path(args.input)
    output_path = Path(args.output)
    image_path  = Path(args.image)

    print(f"Reading {input_path} ...")
    df = pd.read_csv(input_path)
    print(f"  {len(df)} spots  "
          f"{df['track_id'].nunique()} tracks  "
          f"{df['t'].nunique()} frames")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    root = build_trackmate_xml(df, image_path)
    indent(root)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")  # Python 3.9+; harmless if already indented
    tree.write(output_path, encoding="unicode", xml_declaration=True)

    print(f"Saved TrackMate XML → {output_path}")
    print("Open in Fiji/TrackMate via:  Plugins > TrackMate > Load")


if __name__ == "__main__":
    main()
