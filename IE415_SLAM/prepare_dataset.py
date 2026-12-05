"""
==============================================================================
IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors
Milestone 4: Camera-IMU Synchronization & Dataset Preparation
Module: prepare_dataset.py
==============================================================================

Description:
    Extracts a Sensor Logger VIO ZIP archive (camera frames + IMU CSV logs),
    inspects and normalizes timestamps to a common relative time origin (s),
    verifies camera-IMU clock compatibility and temporal overlap, associates
    each chronologically sorted camera frame with linearly interpolated IMU
    measurements, preserves full-rate IMU data, and reconstructs a playable
    MP4 video at the measured camera sampling rate.

Usage:
    python prepare_dataset.py
    python prepare_dataset.py --zip_path data/iphone16_vio.zip --extract_dir data/iphone16_vio
==============================================================================
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd


def _detect_epoch_scale(raw_value: float) -> Tuple[float, str]:
    """Infer Unix epoch unit scale factor to seconds from digit magnitude."""
    abs_val = abs(float(raw_value))
    if abs_val > 1e17:
        return 1e-9, "ns"
    if abs_val > 1e14:
        return 1e-6, "us"
    if abs_val > 1e11:
        return 1e-3, "ms"
    return 1.0, "s"


def extract_dataset_zip(zip_path: Path, extract_dir: Path) -> Path:
    """Extract ZIP archive into extract_dir if not already extracted."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset ZIP not found: {zip_path.resolve()}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir


def parse_camera_frames(camera_dir: Path) -> Tuple[pd.DataFrame, str]:
    """Scan camera directory, parse epoch timestamps from filenames, and sort chronologically."""
    if not camera_dir.exists():
        raise FileNotFoundError(f"Camera directory not found: {camera_dir.resolve()}")

    image_paths = [
        p for p in camera_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not image_paths:
        raise FileNotFoundError(f"No camera images found in: {camera_dir.resolve()}")

    raw_vals: List[int] = []
    valid_paths: List[Path] = []
    for p in image_paths:
        try:
            raw_vals.append(int(p.stem))
            valid_paths.append(p)
        except ValueError:
            continue

    if not valid_paths:
        raise ValueError("No camera images with numeric timestamp filenames found.")

    scale, unit = _detect_epoch_scale(raw_vals[0])
    records = [
        {
            "image_filename": p.name,
            "image_path": str(p),
            "orig_timestamp": raw_ts,
            "epoch_timestamp_s": raw_ts * scale,
        }
        for p, raw_ts in zip(valid_paths, raw_vals)
    ]
    df = pd.DataFrame(records).sort_values("epoch_timestamp_s").reset_index(drop=True)
    df["frame_index"] = np.arange(len(df), dtype=int)
    return df, unit


def parse_imu_csv(csv_path: Path, prefix: str, value_cols: List[str]) -> Tuple[pd.DataFrame, str]:
    """Load a Sensor Logger IMU CSV, normalize time to epoch seconds, and sort."""
    if not csv_path.exists():
        raise FileNotFoundError(f"IMU CSV not found: {csv_path.resolve()}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"IMU CSV is empty: {csv_path.resolve()}")

    scale, unit = _detect_epoch_scale(df["time"].iloc[0])
    out = pd.DataFrame()
    out["orig_time"] = df["time"].astype(np.int64)
    out["epoch_timestamp_s"] = df["time"].astype(np.float64) * scale
    if "seconds_elapsed" in df.columns:
        out["seconds_elapsed"] = df["seconds_elapsed"].astype(np.float64)

    for col in value_cols:
        if col in df.columns:
            out[f"{prefix}_{col}"] = df[col].astype(np.float64)

    out = out.sort_values("epoch_timestamp_s").drop_duplicates("epoch_timestamp_s").reset_index(drop=True)
    return out, unit


def interpolate_columns(
    target_t: np.ndarray,
    src_df: pd.DataFrame,
    cols: List[str],
) -> Dict[str, np.ndarray]:
    """Linearly interpolate source sensor columns onto target_t; NaN outside source span."""
    src_t = src_df["epoch_timestamp_s"].to_numpy(dtype=np.float64)
    t_min, t_max = src_t[0], src_t[-1]
    in_bounds = (target_t >= t_min) & (target_t <= t_max)

    result: Dict[str, np.ndarray] = {}
    for col in cols:
        vals = src_df[col].to_numpy(dtype=np.float64)
        interp_vals = np.interp(target_t, src_t, vals)
        interp_vals = np.where(in_bounds, interp_vals, np.nan)
        result[col] = interp_vals
    return result


def build_video_from_frames(
    frame_paths: List[str],
    output_video_path: Path,
    fps: float,
) -> Tuple[int, int]:
    """Reconstruct an MP4 video from chronologically sorted image files."""
    first = cv2.imread(frame_paths[0])
    if first is None:
        raise IOError(f"Failed to read first camera frame: {frame_paths[0]}")
    height, width = first.shape[:2]

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for fourcc_str in ("mp4v", "avc1"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        candidate = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        if candidate.isOpened():
            writer = candidate
            break
        candidate.release()

    if writer is None:
        raise IOError(f"Could not initialize VideoWriter for {output_video_path}")

    try:
        for path in frame_paths:
            img = cv2.imread(path)
            if img is None:
                raise IOError(f"Failed to read camera frame: {path}")
            if img.shape[1] != width or img.shape[0] != height:
                img = cv2.resize(img, (width, height))
            writer.write(img)
    finally:
        writer.release()

    return width, height


def prepare_dataset(
    zip_path: Path,
    extract_dir: Path,
    results_dir: Path,
) -> Dict[str, Any]:
    """Execute full extraction, timestamp normalization, IMU interpolation, and video export."""
    extract_dataset_zip(zip_path, extract_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Parse camera & IMU streams
    cam_df, cam_unit = parse_camera_frames(extract_dir / "Camera")
    acc_df, acc_unit = parse_imu_csv(extract_dir / "Accelerometer.csv", "acc", ["x", "y", "z"])
    gyro_df, gyro_unit = parse_imu_csv(extract_dir / "Gyroscope.csv", "gyro", ["x", "y", "z"])
    grav_df, grav_unit = parse_imu_csv(extract_dir / "Gravity.csv", "grav", ["x", "y", "z"])
    ori_df, ori_unit = parse_imu_csv(
        extract_dir / "Orientation.csv",
        "ori",
        ["qw", "qx", "qy", "qz", "roll", "pitch", "yaw"],
    )

    # 2. Common relative time origin (earliest epoch across all streams)
    all_mins = [
        float(cam_df["epoch_timestamp_s"].iloc[0]),
        float(acc_df["epoch_timestamp_s"].iloc[0]),
        float(gyro_df["epoch_timestamp_s"].iloc[0]),
        float(grav_df["epoch_timestamp_s"].iloc[0]),
        float(ori_df["epoch_timestamp_s"].iloc[0]),
    ]
    all_maxs = [
        float(cam_df["epoch_timestamp_s"].iloc[-1]),
        float(acc_df["epoch_timestamp_s"].iloc[-1]),
        float(gyro_df["epoch_timestamp_s"].iloc[-1]),
        float(grav_df["epoch_timestamp_s"].iloc[-1]),
        float(ori_df["epoch_timestamp_s"].iloc[-1]),
    ]
    t0_epoch = min(all_mins)
    t_end_epoch = max(all_maxs)

    # Compute temporal overlap between camera and primary IMU (Accelerometer)
    imu_min = max(
        float(acc_df["epoch_timestamp_s"].iloc[0]),
        float(gyro_df["epoch_timestamp_s"].iloc[0]),
        float(grav_df["epoch_timestamp_s"].iloc[0]),
        float(ori_df["epoch_timestamp_s"].iloc[0]),
    )
    imu_max = min(
        float(acc_df["epoch_timestamp_s"].iloc[-1]),
        float(gyro_df["epoch_timestamp_s"].iloc[-1]),
        float(grav_df["epoch_timestamp_s"].iloc[-1]),
        float(ori_df["epoch_timestamp_s"].iloc[-1]),
    )
    cam_min = float(cam_df["epoch_timestamp_s"].iloc[0])
    cam_max = float(cam_df["epoch_timestamp_s"].iloc[-1])

    overlap_start = max(cam_min, imu_min)
    overlap_end = min(cam_max, imu_max)
    overlap_duration_s = max(0.0, overlap_end - overlap_start)
    clocks_compatible = overlap_duration_s > 0.0

    # 3. Build full-rate IMU table on Accelerometer timeline (preserving original timestamps)
    imu_t = acc_df["epoch_timestamp_s"].to_numpy(dtype=np.float64)
    imu_out = pd.DataFrame({
        "orig_time_ns": acc_df["orig_time"],
        "epoch_timestamp_s": np.round(imu_t, 9),
        "timestamp_s": np.round(imu_t - t0_epoch, 9),
    })
    if "seconds_elapsed" in acc_df.columns:
        imu_out["seconds_elapsed"] = acc_df["seconds_elapsed"]

    for col in ("acc_x", "acc_y", "acc_z"):
        imu_out[col] = acc_df[col]
    for src_df, cols in (
        (gyro_df, ["gyro_x", "gyro_y", "gyro_z"]),
        (grav_df, ["grav_x", "grav_y", "grav_z"]),
        (ori_df, ["ori_qw", "ori_qx", "ori_qy", "ori_qz", "ori_roll", "ori_pitch", "ori_yaw"]),
    ):
        interp_map = interpolate_columns(imu_t, src_df, cols)
        for c, arr in interp_map.items():
            imu_out[c] = arr

    imu_csv_path = results_dir / "imu_data.csv"
    imu_out.to_csv(imu_csv_path, index=False)

    # 4. Associate each sorted camera frame with interpolated IMU measurements
    cam_t = cam_df["epoch_timestamp_s"].to_numpy(dtype=np.float64)
    cam_dt = np.diff(cam_t, prepend=cam_t[0])
    in_imu_range = (cam_t >= imu_min) & (cam_t <= imu_max)

    sync_out = pd.DataFrame({
        "frame_index": cam_df["frame_index"],
        "image_filename": cam_df["image_filename"],
        "orig_timestamp_ms": cam_df["orig_timestamp"],
        "epoch_timestamp_s": np.round(cam_t, 6),
        "timestamp_s": np.round(cam_t - t0_epoch, 6),
        "dt_s": np.round(cam_dt, 6),
        "imu_in_range": in_imu_range,
    })

    for src_df, cols in (
        (acc_df, ["acc_x", "acc_y", "acc_z"]),
        (gyro_df, ["gyro_x", "gyro_y", "gyro_z"]),
        (grav_df, ["grav_x", "grav_y", "grav_z"]),
        (ori_df, ["ori_qw", "ori_qx", "ori_qy", "ori_qz", "ori_roll", "ori_pitch", "ori_yaw"]),
    ):
        interp_map = interpolate_columns(cam_t, src_df, cols)
        for c, arr in interp_map.items():
            sync_out[c] = arr

    sync_csv_path = results_dir / "synchronized_data.csv"
    sync_out.to_csv(sync_csv_path, index=False)

    # 5. Reconstruct playable video at measured camera sampling rate
    cam_duration = cam_max - cam_min
    measured_cam_fps = (len(cam_df) - 1) / cam_duration if cam_duration > 0 and len(cam_df) > 1 else 30.0
    video_path = results_dir / "iphone16_vio_video.mp4"
    width, height = build_video_from_frames(
        cam_df["image_path"].tolist(), video_path, fps=measured_cam_fps
    )

    # 6. Compute summary statistics
    cam_intervals = np.diff(cam_t) if len(cam_t) > 1 else np.array([0.0])

    def _rate(df_stream: pd.DataFrame) -> float:
        t = df_stream["epoch_timestamp_s"].to_numpy(dtype=np.float64)
        dur = t[-1] - t[0]
        return float((len(t) - 1) / dur) if dur > 0 and len(t) > 1 else 0.0

    summary: Dict[str, Any] = {
        "dataset_zip": str(zip_path),
        "extracted_dir": str(extract_dir),
        "timestamp_units": {
            "camera": cam_unit,
            "accelerometer": acc_unit,
            "gyroscope": gyro_unit,
            "gravity": grav_unit,
            "orientation": ori_unit,
        },
        "time_origin_epoch_s": round(t0_epoch, 6),
        "total_recording_duration_s": round(t_end_epoch - t0_epoch, 4),
        "clocks_compatible": clocks_compatible,
        "camera": {
            "frame_count": int(len(cam_df)),
            "resolution_px": [int(width), int(height)],
            "duration_s": round(cam_duration, 4),
            "measured_fps": round(float(measured_cam_fps), 3),
            "min_dt_s": round(float(np.min(cam_intervals)), 6),
            "median_dt_s": round(float(np.median(cam_intervals)), 6),
            "max_gap_s": round(float(np.max(cam_intervals)), 6),
            "frames_within_imu_span": int(np.sum(in_imu_range)),
        },
        "imu_samples": {
            "accelerometer": int(len(acc_df)),
            "gyroscope": int(len(gyro_df)),
            "gravity": int(len(grav_df)),
            "orientation": int(len(ori_df)),
        },
        "imu_frequencies_hz": {
            "accelerometer": round(_rate(acc_df), 2),
            "gyroscope": round(_rate(gyro_df), 2),
            "gravity": round(_rate(grav_df), 2),
            "orientation": round(_rate(ori_df), 2),
        },
        "temporal_overlap": {
            "overlap_start_rel_s": round(overlap_start - t0_epoch, 4),
            "overlap_end_rel_s": round(overlap_end - t0_epoch, 4),
            "overlap_duration_s": round(overlap_duration_s, 4),
            "camera_coverage_pct": round((overlap_duration_s / cam_duration * 100.0) if cam_duration > 0 else 0.0, 2),
        },
        "outputs": {
            "synchronized_csv": str(sync_csv_path),
            "imu_csv": str(imu_csv_path),
            "video_mp4": str(video_path),
            "summary_json": str(results_dir / "dataset_summary.json"),
        },
    }

    summary_path = results_dir / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="IE415 SLAM - Milestone 4: Camera-IMU Dataset Synchronization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--zip_path", type=str, default="data/iphone16_vio.zip", help="Path to Sensor Logger ZIP.")
    parser.add_argument("--extract_dir", type=str, default="data/iphone16_vio", help="Target extraction directory.")
    parser.add_argument("--results_dir", type=str, default="results", help="Output directory for synchronized files.")
    return parser


def main() -> None:
    """Main CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent

    def _resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (script_dir / path)

    try:
        summary = prepare_dataset(
            zip_path=_resolve(args.zip_path),
            extract_dir=_resolve(args.extract_dir),
            results_dir=_resolve(args.results_dir),
        )
        cam = summary["camera"]
        print("\n" + "=" * 65)
        print("  IE415 SLAM - MILESTONE 4 DATASET SYNCHRONIZATION COMPLETE")
        print("=" * 65)
        print(f"  Resolution        : {cam['resolution_px'][0]} x {cam['resolution_px'][1]} px")
        print(f"  Camera Frames     : {cam['frame_count']} ({cam['measured_fps']:.2f} FPS, max gap {cam['max_gap_s']:.4f} s)")
        print(f"  IMU Samples       : {summary['imu_samples']}")
        print(f"  IMU Rates (Hz)    : {summary['imu_frequencies_hz']}")
        print(f"  Total Duration    : {summary['total_recording_duration_s']:.2f} s")
        print(f"  Overlap Duration  : {summary['temporal_overlap']['overlap_duration_s']:.2f} s "
              f"({summary['temporal_overlap']['camera_coverage_pct']:.2f}% of camera)")
        print(f"  Clocks Compatible : {summary['clocks_compatible']}")
        print(f"  Summary JSON      : {summary['outputs']['summary_json']}")
        print("=" * 65 + "\n")
    except Exception as exc:
        print(f"\n[ERROR] Dataset preparation failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
