"""
==============================================================================
IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors
Milestone 2: Monocular Camera Calibration & 3D Pose Estimation
Module: calibrate_camera.py
==============================================================================

Description:
    Performs monocular camera intrinsic calibration using checkerboard images
    or a recorded checkerboard video stream. Computes the 3x3 camera intrinsic
    matrix (K) and lens distortion coefficients (D) via OpenCV's
    cv2.calibrateCamera, and saves the parameters to JSON or NPZ.

Usage:
    # Calibrate from a recorded video (sampling every 15 frames)
    python calibrate_camera.py --video data/calib_video.MOV --cols 9 --rows 6 --square_size 0.025

    # Calibrate from a folder or glob of images
    python calibrate_camera.py --images "data/calib_imgs/*.jpg" --cols 9 --rows 6 --square_size 0.025
==============================================================================
"""

import argparse
import glob
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


def build_object_points(cols: int, rows: int, square_size: float) -> np.ndarray:
    """Create 3D planar object coordinates for checkerboard inner corners."""
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size)
    return objp


def detect_checkerboard_corners(
    image: np.ndarray,
    cols: int,
    rows: int,
) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Detect and subpixel-refine checkerboard inner corners in a BGR or grayscale image.

    Args:
        image: Input BGR or grayscale image.
        cols: Inner corners horizontally.
        rows: Inner corners vertically.

    Returns:
        Tuple (found, refined_corners).
    """
    if image is None or image.size == 0:
        return False, None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    if not found or corners is None:
        return False, None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, refined


def collect_frames_from_images(images_spec: str) -> List[Tuple[str, np.ndarray]]:
    """Load calibration images from a directory path or glob pattern."""
    spec_path = Path(images_spec)
    if spec_path.is_dir():
        paths = sorted(
            p for p in spec_path.iterdir() if p.suffix.lower() in SUPPORTED_IMAGE_EXTS
        )
    else:
        paths = sorted(Path(p) for p in glob.glob(images_spec))

    if not paths:
        raise FileNotFoundError(f"No calibration images found matching: {images_spec}")

    frames: List[Tuple[str, np.ndarray]] = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            frames.append((p.name, img))
    return frames


def collect_frames_from_zip(
    zip_path: Path,
    frame_step: int = 10,
    max_frames: Optional[int] = 60,
) -> List[Tuple[str, np.ndarray]]:
    """Sample image frames at regular intervals from a Sensor Logger calibration ZIP."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Calibration ZIP not found: {zip_path.resolve()}")

    frames: List[Tuple[str, np.ndarray]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        img_names = sorted(
            n for n in zf.namelist()
            if Path(n).suffix.lower() in SUPPORTED_IMAGE_EXTS
        )
        if not img_names:
            raise FileNotFoundError(f"No calibration images found inside ZIP: {zip_path}")

        step = max(1, frame_step)
        for idx in range(0, len(img_names), step):
            name = img_names[idx]
            data = np.frombuffer(zf.read(name), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None:
                frames.append((Path(name).name, img))
                if max_frames is not None and len(frames) >= max_frames:
                    break

    return frames


def collect_frames_from_video(
    video_path: Path,
    frame_step: int = 15,
    max_frames: Optional[int] = 60,
) -> List[Tuple[str, np.ndarray]]:
    """Sample frames at regular intervals from a calibration video file."""
    if not video_path.exists():
        raise FileNotFoundError(f"Calibration video not found: {video_path.resolve()}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open calibration video: {video_path.resolve()}")

    frames: List[Tuple[str, np.ndarray]] = []
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if frame_idx % max(1, frame_step) == 0:
                frames.append((f"frame_{frame_idx:05d}", frame))
                if max_frames is not None and len(frames) >= max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()

    return frames


def collect_frames_from_zip(
    zip_path: Path,
    frame_step: int = 10,
    max_frames: Optional[int] = 60,
) -> List[Tuple[str, np.ndarray]]:
    """Sample image frames at regular intervals from a Sensor Logger calibration ZIP."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Calibration ZIP not found: {zip_path.resolve()}")

    frames: List[Tuple[str, np.ndarray]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        img_names = sorted(
            n for n in zf.namelist()
            if Path(n).suffix.lower() in SUPPORTED_IMAGE_EXTS
        )
        if not img_names:
            raise FileNotFoundError(f"No calibration images found inside ZIP: {zip_path}")

        step = max(1, frame_step)
        for idx in range(0, len(img_names), step):
            name = img_names[idx]
            data = np.frombuffer(zf.read(name), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None:
                frames.append((Path(name).name, img))
                if max_frames is not None and len(frames) >= max_frames:
                    break

    return frames


def calibrate_camera_from_frames(
    frames: List[Tuple[str, np.ndarray]],
    cols: int = 9,
    rows: int = 6,
    square_size: float = 0.025,
    annotated_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Run OpenCV checkerboard camera calibration on a list of (label, image) frames.

    Returns:
        Dictionary containing camera_matrix, dist_coeffs, rms_error, image size,
        and calibration metadata.
    """
    if not frames:
        raise ValueError("No frames provided for camera calibration.")

    objp = build_object_points(cols, rows, square_size)
    obj_points: List[np.ndarray] = []
    img_points: List[np.ndarray] = []
    image_size: Optional[Tuple[int, int]] = None
    used_labels: List[str] = []

    if annotated_dir is not None:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    for label, img in frames:
        h, w = img.shape[:2]
        if image_size is None:
            image_size = (w, h)
        elif (w, h) != image_size:
            raise ValueError(
                f"Inconsistent image resolution in '{label}': {(w, h)} vs {image_size}"
            )

        found, corners = detect_checkerboard_corners(img, cols, rows)
        if found and corners is not None:
            obj_points.append(objp)
            img_points.append(corners)
            used_labels.append(label)

            if annotated_dir is not None:
                vis = img.copy()
                cv2.drawChessboardCorners(vis, (cols, rows), corners, found)
                cv2.imwrite(str(annotated_dir / f"{Path(label).stem}_corners.png"), vis)

    if len(obj_points) < 3:
        raise RuntimeError(
            f"Insufficient valid checkerboard detections ({len(obj_points)}/{len(frames)}). "
            f"Need at least 3 valid views (recommended: 15-30 varied views)."
        )

    assert image_size is not None
    rms_error, camera_matrix, dist_coeffs, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None
    )

    return {
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
        "rms_reprojection_error": float(rms_error),
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "board_cols": int(cols),
        "board_rows": int(rows),
        "square_size_m": float(square_size),
        "frames_evaluated": len(frames),
        "frames_used": len(used_labels),
    }


def save_calibration(calib_data: Dict[str, Any], output_path: Path) -> None:
    """Save calibration parameters to JSON or NPZ based on file extension."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".npz":
        np.savez(
            str(output_path),
            camera_matrix=np.array(calib_data["camera_matrix"], dtype=np.float64),
            dist_coeffs=np.array(calib_data["dist_coeffs"], dtype=np.float64),
            rms_reprojection_error=np.array([calib_data["rms_reprojection_error"]]),
            image_size=np.array([calib_data["image_width"], calib_data["image_height"]]),
        )
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(calib_data, f, indent=2)


def load_calibration(calib_path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Load camera_matrix (3x3 float64) and dist_coeffs (1xN float64) from JSON or NPZ.
    """
    if not calib_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {calib_path.resolve()}")

    if calib_path.suffix.lower() == ".npz":
        data = np.load(str(calib_path))
        camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
        dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64).reshape(1, -1)
        meta: Dict[str, Any] = {}
        if "rms_reprojection_error" in data:
            meta["rms_reprojection_error"] = float(data["rms_reprojection_error"][0])
        return camera_matrix, dist_coeffs, meta

    with open(calib_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64).reshape(1, -1)
    return camera_matrix, dist_coeffs, data


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="IE415 SLAM - Milestone 2: Checkerboard Camera Calibration",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--images",
        type=str,
        help="Directory path or glob pattern for checkerboard calibration images.",
    )
    src.add_argument(
        "--video",
        type=str,
        help="Path to recorded checkerboard calibration video (.MOV, .mp4, .avi).",
    )
    src.add_argument(
        "--zip",
        type=str,
        help="Path to Sensor Logger calibration ZIP containing JPEG images.",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=9,
        help="Number of inner checkerboard corners horizontally.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=6,
        help="Number of inner checkerboard corners vertically.",
    )
    parser.add_argument(
        "--square_size",
        type=float,
        default=0.025,
        help="Physical checkerboard square side length in meters.",
    )
    parser.add_argument(
        "--frame_step",
        type=int,
        default=15,
        help="Sample every N-th frame when calibrating from --video.",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=60,
        help="Maximum number of frames to sample from --video.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="calibration/camera_calibration.json",
        help="Output calibration file path (.json or .npz).",
    )
    parser.add_argument(
        "--save_annotated",
        type=str,
        default=None,
        help="Optional directory to save images with detected checkerboard corners.",
    )
    return parser


def main() -> None:
    """Main CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent

    try:
        if args.images:
            img_spec = args.images
            if not Path(img_spec).is_absolute() and not Path(img_spec).exists():
                candidate = script_dir / img_spec
                if candidate.exists() or glob.glob(str(candidate)):
                    img_spec = str(candidate)
            frames = collect_frames_from_images(img_spec)
        elif args.zip:
            zip_path = Path(args.zip)
            if not zip_path.is_absolute():
                zip_path = script_dir / zip_path
            frames = collect_frames_from_zip(
                zip_path, frame_step=args.frame_step, max_frames=args.max_frames
            )
        else:
            vid_path = Path(args.video)
            if not vid_path.is_absolute():
                vid_path = script_dir / vid_path
            frames = collect_frames_from_video(
                vid_path, frame_step=args.frame_step, max_frames=args.max_frames
            )

        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = script_dir / out_path

        ann_dir = None
        if args.save_annotated:
            ann_dir = Path(args.save_annotated)
            if not ann_dir.is_absolute():
                ann_dir = script_dir / ann_dir

        print(f"[INFO] Evaluating {len(frames)} calibration frames ({args.cols}x{args.rows} inner corners)...")
        calib = calibrate_camera_from_frames(
            frames=frames,
            cols=args.cols,
            rows=args.rows,
            square_size=args.square_size,
            annotated_dir=ann_dir,
        )
        save_calibration(calib, out_path)

        k = np.array(calib["camera_matrix"])
        d = calib["dist_coeffs"]
        print("\n" + "=" * 65)
        print("  IE415 SLAM - CAMERA CALIBRATION COMPLETE")
        print("=" * 65)
        print(f"  Resolution        : {calib['image_width']} x {calib['image_height']} px")
        print(f"  Frames used       : {calib['frames_used']} / {calib['frames_evaluated']}")
        print(f"  RMS Reproj. Error : {calib['rms_reprojection_error']:.4f} px")
        print(f"  fx, fy            : {k[0, 0]:.2f}, {k[1, 1]:.2f} px")
        print(f"  cx, cy            : {k[0, 2]:.2f}, {k[1, 2]:.2f} px")
        print(f"  Distortion (D)    : {[round(float(x), 6) for x in d]}")
        print(f"  Saved to          : {out_path.resolve()}")
        print("=" * 65 + "\n")
    except Exception as exc:
        print(f"\n[ERROR] Calibration failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

