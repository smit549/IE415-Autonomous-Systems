"""
==============================================================================
IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors
Milestone 2: Monocular Camera Calibration & 3D Pose Estimation
Module: plot_trajectory.py
==============================================================================

Description:
    Generates a 2D camera trajectory and distance-over-time plot (PNG) from
    a Milestone 2 pose-enabled detection CSV for a single fixed ArUco marker.
    Leaves visible gaps whenever marker pose is unavailable across frames.
    Uses only OpenCV, NumPy, and Pandas (no extra plotting dependencies).

Usage:
    python plot_trajectory.py --csv results/real_test_pose.csv --output results/trajectory.png
    python plot_trajectory.py --csv results/real_test_pose.csv --marker_id 1 --total_frames 625
==============================================================================
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd


def _compute_bounds(values: np.ndarray, pad_frac: float = 0.12, min_span: float = 0.2) -> Tuple[float, float]:
    """Compute padded axis bounds guarding against degenerate zero-span ranges."""
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    span = vmax - vmin
    if span < min_span:
        center = 0.5 * (vmin + vmax)
        half = 0.5 * min_span
        return center - half, center + half
    pad = span * pad_frac
    return vmin - pad, vmax + pad


def _split_contiguous_segments(frames: np.ndarray) -> List[Tuple[int, int]]:
    """
    Return index slices [start, end) for contiguous frame sequences.
    Any frame_number jump > 1 creates a break so gaps are left unconnected.
    """
    if len(frames) == 0:
        return []
    segments: List[Tuple[int, int]] = []
    seg_start = 0
    for i in range(1, len(frames)):
        if int(frames[i]) - int(frames[i - 1]) > 1:
            segments.append((seg_start, i))
            seg_start = i
    segments.append((seg_start, len(frames)))
    return segments


def _draw_grid_and_axes(
    canvas: np.ndarray,
    box: Tuple[int, int, int, int],
    x_bounds: Tuple[float, float],
    y_bounds: Tuple[float, float],
    x_label: str,
    y_label: str,
    title: str,
) -> None:
    """Draw plot frame, grid lines, tick labels, and axis titles inside box (x0, y0, w, h)."""
    x0, y0, w, h = box
    x1, y1 = x0 + w, y0 + h
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.rectangle(canvas, (x0, y0), (x1, y1), (250, 250, 250), -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (90, 90, 90), 1)

    num_ticks = 5
    for i in range(num_ticks + 1):
        frac = i / num_ticks
        gx = int(round(x0 + frac * w))
        gy = int(round(y1 - frac * h))
        if 0 < i < num_ticks:
            cv2.line(canvas, (gx, y0), (gx, y1), (225, 225, 225), 1)
            cv2.line(canvas, (x0, gy), (x1, gy), (225, 225, 225), 1)

        xv = x_bounds[0] + frac * (x_bounds[1] - x_bounds[0])
        yv = y_bounds[0] + frac * (y_bounds[1] - y_bounds[0])
        cv2.putText(canvas, f"{xv:.2f}", (gx - 18, y1 + 18), font, 0.38, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{yv:.2f}", (x0 - 48, gy + 4), font, 0.38, (60, 60, 60), 1, cv2.LINE_AA)

    cv2.putText(canvas, title, (x0 + 8, y0 - 10), font, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, x_label, (x0 + w // 2 - 65, y1 + 38), font, 0.44, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(canvas, y_label, (max(8, x0 - 55), y0 - 28), font, 0.42, (30, 30, 30), 1, cv2.LINE_AA)


def _map_point(
    x: float,
    y: float,
    box: Tuple[int, int, int, int],
    x_bounds: Tuple[float, float],
    y_bounds: Tuple[float, float],
) -> Tuple[int, int]:
    """Map data coordinates (x, y) into pixel coordinates inside box (x0, y0, w, h)."""
    x0, y0, w, h = box
    nx = (x - x_bounds[0]) / (x_bounds[1] - x_bounds[0])
    ny = (y - y_bounds[0]) / (y_bounds[1] - y_bounds[0])
    px = int(round(x0 + nx * w))
    py = int(round(y0 + h - ny * h))
    return px, py


def generate_trajectory_plot(
    csv_path: Path,
    output_path: Path,
    marker_id: Optional[int] = None,
    total_frames: Optional[int] = None,
) -> Path:
    """
    Generate a 2-panel trajectory PNG (top-down X-Z + distance vs time) for one marker.
    Leaves gaps wherever pose observations are missing across frames.
    """
    df = pd.read_csv(csv_path)
    required_cols = {"frame_number", "timestamp_seconds", "marker_id", "cam_pos_x", "cam_pos_z", "distance_m"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required pose columns: {sorted(missing)}")

    df = df.dropna(subset=["cam_pos_x", "cam_pos_z", "distance_m"]).copy()
    if df.empty:
        raise ValueError("No valid 3D pose observations found in CSV to plot.")

    if marker_id is None:
        marker_id = int(df["marker_id"].value_counts().index[0])

    mdf = df[df["marker_id"] == marker_id].sort_values("frame_number").drop_duplicates("frame_number")
    if mdf.empty:
        raise ValueError(f"No valid pose observations found for marker_id={marker_id}.")

    frames = mdf["frame_number"].to_numpy(dtype=int)
    times = mdf["timestamp_seconds"].to_numpy(dtype=float)
    cam_x = mdf["cam_pos_x"].to_numpy(dtype=float)
    cam_z = mdf["cam_pos_z"].to_numpy(dtype=float)
    dists = mdf["distance_m"].to_numpy(dtype=float)

    segments = _split_contiguous_segments(frames)
    span_frames = total_frames if (total_frames is not None and total_frames > 0) else (int(frames[-1]) + 1)
    coverage_pct = (len(frames) / max(1, span_frames)) * 100.0

    width, height = 1400, 720
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Header banner
    cv2.putText(
        canvas,
        f"IE415 SLAM M2 - Camera Trajectory (Fixed Marker ID {marker_id})",
        (40, 36),
        font,
        0.75,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Valid Pose Frames: {len(frames)} / {span_frames} ({coverage_pct:.1f}%) | "
        f"Contiguous Segments: {len(segments)} (gaps left unconnected)",
        (40, 62),
        font,
        0.48,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )

    # Left panel: Top-down X vs Z in marker frame (include marker origin (0, 0))
    left_box = (80, 125, 560, 520)
    x_bounds = _compute_bounds(np.append(cam_x, 0.0))
    z_bounds = _compute_bounds(np.append(cam_z, 0.0))
    _draw_grid_and_axes(
        canvas,
        left_box,
        x_bounds,
        z_bounds,
        x_label="Camera X in Marker Frame (m)",
        y_label="Z (m)",
        title="Top-Down Camera Trajectory (Marker Frame X-Z)",
    )

    # Draw fixed marker at origin (0, 0)
    mx, mz = _map_point(0.0, 0.0, left_box, x_bounds, z_bounds)
    cv2.rectangle(canvas, (mx - 7, mz - 7), (mx + 7, mz + 7), (0, 0, 0), 2)
    cv2.putText(canvas, f"M{marker_id}", (mx + 10, mz + 4), font, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

    for s, e in segments:
        pts = [_map_point(cam_x[i], cam_z[i], left_box, x_bounds, z_bounds) for i in range(s, e)]
        for k in range(1, len(pts)):
            cv2.line(canvas, pts[k - 1], pts[k], (200, 90, 20), 2, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(canvas, pt, 2, (220, 120, 30), -1, cv2.LINE_AA)

    # Start & end markers on left panel
    sx, sz = _map_point(cam_x[0], cam_z[0], left_box, x_bounds, z_bounds)
    ex, ez = _map_point(cam_x[-1], cam_z[-1], left_box, x_bounds, z_bounds)
    cv2.circle(canvas, (sx, sz), 6, (40, 170, 40), -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (ex - 5, ez - 5), (ex + 5, ez + 5), (30, 30, 220), -1)

    # Right panel: Distance vs Timestamp
    right_box = (760, 125, 580, 520)
    t_bounds = _compute_bounds(times, pad_frac=0.05, min_span=1.0)
    d_bounds = _compute_bounds(dists, pad_frac=0.12, min_span=0.2)
    _draw_grid_and_axes(
        canvas,
        right_box,
        t_bounds,
        d_bounds,
        x_label="Timestamp (s)",
        y_label="Dist (m)",
        title="Camera-to-Marker Distance Over Time",
    )

    for s, e in segments:
        pts = [_map_point(times[i], dists[i], right_box, t_bounds, d_bounds) for i in range(s, e)]
        for k in range(1, len(pts)):
            cv2.line(canvas, pts[k - 1], pts[k], (30, 130, 210), 2, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(canvas, pt, 2, (30, 130, 210), -1, cv2.LINE_AA)

    # Legend footer
    cv2.circle(canvas, (85, 690), 5, (40, 170, 40), -1, cv2.LINE_AA)
    cv2.putText(canvas, "Start", (97, 694), font, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (155, 685), (165, 695), (30, 30, 220), -1)
    cv2.putText(canvas, "End", (173, 694), font, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (225, 684), (237, 696), (0, 0, 0), 2)
    cv2.putText(canvas, f"Fixed Marker {marker_id} (0,0)", (245, 694), font, 0.42, (40, 40, 40), 1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="IE415 SLAM - Milestone 2: Plot Camera Trajectory from Pose CSV",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--csv", type=str, required=True, help="Path to pose-enabled CSV.")
    parser.add_argument("--output", type=str, default="results/camera_trajectory.png", help="Output PNG path.")
    parser.add_argument("--marker_id", type=int, default=None, help="Target marker ID (defaults to most observed).")
    parser.add_argument("--total_frames", type=int, default=None, help="Optional total frame count for coverage %.")
    return parser


def main() -> None:
    """Main CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = script_dir / csv_path
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = script_dir / out_path

    try:
        saved = generate_trajectory_plot(
            csv_path=csv_path,
            output_path=out_path,
            marker_id=args.marker_id,
            total_frames=args.total_frames,
        )
        print(f"[INFO] Trajectory plot saved to: {saved.resolve()}")
    except Exception as exc:
        print(f"[ERROR] Failed to generate trajectory plot: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

