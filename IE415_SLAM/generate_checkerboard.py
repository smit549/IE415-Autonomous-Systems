"""
==============================================================================
IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors
Milestone 2: Monocular Camera Calibration & 3D Pose Estimation
Module: generate_checkerboard.py
==============================================================================

Description:
    Generates a high-resolution, printable checkerboard calibration pattern
    with exact physical square dimensions at a target print DPI.

Usage:
    # Generate default 9x6 inner-corner checkerboard (25 mm squares, 300 DPI)
    python generate_checkerboard.py

    # Custom grid size and square dimension
    python generate_checkerboard.py --cols 9 --rows 6 --square_size_mm 25 --dpi 300
==============================================================================
"""

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def generate_checkerboard_image(
    cols: int = 9,
    rows: int = 6,
    square_size_mm: float = 25.0,
    dpi: int = 300,
    margin_mm: float = 15.0,
) -> Tuple[np.ndarray, int, int]:
    """
    Generate a printable grayscale checkerboard image with physical scale metadata.

    Args:
        cols: Number of inner corners along the horizontal axis (squares = cols + 1).
        rows: Number of inner corners along the vertical axis (squares = rows + 1).
        square_size_mm: Physical side length of each square in millimeters.
        dpi: Target print resolution in dots per inch.
        margin_mm: White quiet-zone margin around the board in millimeters.

    Returns:
        Tuple of (image_array, square_px, total_squares_tuple_flat_unused -> width_px, height_px).
    """
    if cols < 2 or rows < 2:
        raise ValueError("Checkerboard must have at least 2x2 inner corners.")
    if square_size_mm <= 0 or dpi <= 0:
        raise ValueError("Square size and DPI must be positive.")

    num_squares_x = cols + 1
    num_squares_y = rows + 1

    px_per_mm = dpi / 25.4
    square_px = max(10, int(round(square_size_mm * px_per_mm)))
    margin_px = max(20, int(round(margin_mm * px_per_mm)))
    footer_px = max(40, int(round(12.0 * px_per_mm)))

    board_w = num_squares_x * square_px
    board_h = num_squares_y * square_px

    total_w = board_w + 2 * margin_px
    total_h = board_h + 2 * margin_px + footer_px

    # Create white canvas
    canvas = np.full((total_h, total_w), 255, dtype=np.uint8)

    # Draw alternating black and white squares
    for r in range(num_squares_y):
        for c in range(num_squares_x):
            if (r + c) % 2 == 0:
                y0 = margin_px + r * square_px
                x0 = margin_px + c * square_px
                canvas[y0 : y0 + square_px, x0 : x0 + square_px] = 0

    # Add thin outer border guide & calibration metadata footer
    label = (
        f"IE415 SLAM Checkerboard | Inner Corners: {cols}x{rows} "
        f"({num_squares_x}x{num_squares_y} squares) | "
        f"Square: {square_size_mm:.1f} mm @ {dpi} DPI | "
        f"PRINT AT 100% SCALE (DO NOT FIT TO PAGE)"
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, dpi / 450.0)
    thickness = max(1, int(round(dpi / 200.0)))
    text_y = margin_px + board_h + int(footer_px * 0.7)
    cv2.putText(
        canvas,
        label,
        (margin_px, text_y),
        font,
        font_scale,
        0,
        thickness,
        cv2.LINE_AA,
    )

    return canvas, total_w, total_h


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="IE415 SLAM - Milestone 2: Generate Printable Checkerboard Pattern",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=9,
        help="Number of inner corners horizontally (squares = cols + 1).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=6,
        help="Number of inner corners vertically (squares = rows + 1).",
    )
    parser.add_argument(
        "--square_size_mm",
        type=float,
        default=25.0,
        help="Physical side length of each square in millimeters.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Target print resolution in DPI.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="calibration/checkerboard_9x6_25mm.png",
        help="Output PNG path for the printable checkerboard.",
    )
    return parser


def main() -> None:
    """Main CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = script_dir / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img, width, height = generate_checkerboard_image(
        cols=args.cols,
        rows=args.rows,
        square_size_mm=args.square_size_mm,
        dpi=args.dpi,
    )
    cv2.imwrite(str(out_path), img)

    print("\n" + "=" * 65)
    print("  IE415 SLAM - CHECKERBOARD GENERATED")
    print("=" * 65)
    print(f"  Inner corners     : {args.cols} x {args.rows}")
    print(f"  Total squares     : {args.cols + 1} x {args.rows + 1}")
    print(f"  Square size       : {args.square_size_mm:.2f} mm")
    print(f"  Print DPI         : {args.dpi}")
    print(f"  Image dimensions  : {width} x {height} px")
    print(f"  Saved to          : {out_path.resolve()}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()

