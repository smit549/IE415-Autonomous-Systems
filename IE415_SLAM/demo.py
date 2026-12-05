"""
==============================================================================
IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors
Milestone 7: Interactive Offline SLAM Demonstration Interface
Module: demo.py
==============================================================================

Description:
    Lightweight offline desktop demonstration interface using OpenCV, NumPy,
    and Pandas. Displays recorded iPhone camera frames with ArUco detections
    and XYZ pose axes on the left, and progressively drawn baseline VIO vs.
    landmark-corrected SLAM trajectories in a common world frame on the right.

    Also supports processing a new compatible Sensor Logger ZIP through the
    existing M4 -> M5 -> M6 pipeline into isolated directories so existing
    results remain untouched.

Controls (in OpenCV window):
    Space / P   : Play / Pause
    R           : Restart playback from frame 0
    + / = / ]   : Increase playback speed
    - / [       : Decrease playback speed
    N           : Step forward 1 frame (while paused)
    Q / ESC     : Quit

Usage:
    # Launch offline playback on existing results/
    python demo.py

    # Process a new Sensor Logger ZIP into isolated folders and launch demo
    python demo.py --process_zip data/new_session.zip --run_name new_session
==============================================================================
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from prepare_dataset import prepare_dataset
from run_slam import run_slam_pipeline
from run_vio import run_vio_pipeline

SPEED_STEPS = [0.25, 0.5, 1.0, 1.5, 2.0, 4.0]
WINDOW_NAME = "IE415 SLAM - Offline Dataset Playback (NOT Live Stream)"


def _compute_plot_bounds(
    bx: np.ndarray, bz: np.ndarray, sx: np.ndarray, sz: np.ndarray, landmark_map: Dict[str, Any]
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Compute common X-Z axis bounds across baseline, SLAM, and landmarks."""
    lm_x = [v["position_w_m"][0] for v in landmark_map.values()]
    lm_z = [v["position_w_m"][2] for v in landmark_map.values()]
    all_x = np.concatenate([bx, sx, np.array(lm_x, dtype=float)])
    all_z = np.concatenate([bz, sz, np.array(lm_z, dtype=float)])

    def _pad(arr: np.ndarray, min_span: float = 0.4) -> Tuple[float, float]:
        vmin, vmax = float(np.min(arr)), float(np.max(arr))
        span = vmax - vmin
        if span < min_span:
            c = 0.5 * (vmin + vmax)
            return c - 0.5 * min_span, c + 0.5 * min_span
        p = 0.14 * span
        return vmin - p, vmax + p

    return _pad(all_x), _pad(all_z)


def render_demo_frame(
    video_frame: np.ndarray,
    idx: int,
    slam_df: pd.DataFrame,
    landmark_map: Dict[str, Any],
    cum_corrections: np.ndarray,
    xb: Tuple[float, float],
    zb: Tuple[float, float],
    playing: bool,
    speed: float,
) -> np.ndarray:
    """Compose a 1280x720 offline demo frame with left video panel and right progressive plot."""
    win_w, win_h = 1280, 720
    canvas = np.full((win_h, win_w, 3), 245, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Top banner explicitly labeling offline dataset playback
    cv2.rectangle(canvas, (0, 0), (win_w, 38), (28, 32, 38), -1)
    cv2.putText(
        canvas,
        "OFFLINE DATASET PLAYBACK (NOT LIVE STREAM)  |  IE415 Visual-Inertial SLAM M7 Demo",
        (16, 25),
        font,
        0.58,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    state_txt = "PLAYING" if playing else "PAUSED"
    cv2.putText(
        canvas,
        f"{state_txt} ({speed:.2f}x)",
        (win_w - 200, 25),
        font,
        0.55,
        (90, 230, 120) if playing else (0, 200, 255),
        1,
        cv2.LINE_AA,
    )

    # Left panel: recorded camera frame scaled cleanly to fit 380x676
    panel_x, panel_y, panel_w, panel_h = 12, 46, 376, 666
    fh, fw = video_frame.shape[:2]
    scale = min(panel_w / fw, panel_h / fh)
    rw, rh = int(round(fw * scale)), int(round(fh * scale))
    resized = cv2.resize(video_frame, (rw, rh), interpolation=cv2.INTER_AREA)
    x_off = panel_x + (panel_w - rw) // 2
    y_off = panel_y + (panel_h - rh) // 2
    canvas[y_off : y_off + rh, x_off : x_off + rw] = resized
    cv2.rectangle(canvas, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (120, 120, 120), 1)

    # Right top: Progressive Trajectory Plot (Baseline VIO vs SLAM Corrected)
    plot_x, plot_y, plot_w, plot_h = 460, 74, 790, 440
    cv2.rectangle(canvas, (plot_x, plot_y), (plot_x + plot_w, plot_y + plot_h), (255, 255, 255), -1)
    cv2.rectangle(canvas, (plot_x, plot_y), (plot_x + plot_w, plot_y + plot_h), (90, 90, 90), 1)
    cv2.putText(
        canvas,
        "Progressive Trajectory Comparison (Common Landmark World Frame X-Z)",
        (plot_x, plot_y - 10),
        font,
        0.54,
        (25, 25, 25),
        1,
        cv2.LINE_AA,
    )

    for i in range(6):
        f = i / 5.0
        gx = int(round(plot_x + f * plot_w))
        gy = int(round(plot_y + plot_h - f * plot_h))
        if 0 < i < 5:
            cv2.line(canvas, (gx, plot_y), (gx, plot_y + plot_h), (232, 232, 232), 1)
            cv2.line(canvas, (plot_x, gy), (plot_x + plot_w, gy), (232, 232, 232), 1)
        xv = xb[0] + f * (xb[1] - xb[0])
        zv = zb[0] + f * (zb[1] - zb[0])
        cv2.putText(canvas, f"{xv:.2f}", (gx - 18, plot_y + plot_h + 16), font, 0.36, (70, 70, 70), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{zv:.2f}", (plot_x - 46, gy + 4), font, 0.36, (70, 70, 70), 1, cv2.LINE_AA)

    def _map(x: float, z: float) -> Tuple[int, int]:
        px = int(round(plot_x + (x - xb[0]) / (xb[1] - xb[0]) * plot_w))
        pz = int(round(plot_y + plot_h - (z - zb[0]) / (zb[1] - zb[0]) * plot_h))
        return px, pz

    bx = slam_df["base_pos_x"].to_numpy(dtype=float)
    bz = slam_df["base_pos_z"].to_numpy(dtype=float)
    sx = slam_df["slam_pos_x"].to_numpy(dtype=float)
    sz = slam_df["slam_pos_z"].to_numpy(dtype=float)
    events = slam_df["correction_event"].tolist()

    bpts = [_map(bx[k], bz[k]) for k in range(idx + 1)]
    spts = [_map(sx[k], sz[k]) for k in range(idx + 1)]
    for k in range(1, len(bpts)):
        cv2.line(canvas, bpts[k - 1], bpts[k], (165, 165, 165), 2, cv2.LINE_AA)
    for k in range(1, len(spts)):
        cv2.line(canvas, spts[k - 1], spts[k], (210, 90, 20), 2, cv2.LINE_AA)
        if events[k] in ("CORRECTION", "RELOCALIZATION"):
            cv2.circle(canvas, spts[k], 3, (0, 165, 255), -1, cv2.LINE_AA)

    for mid_str, lm in landmark_map.items():
        lx, lz = _map(lm["position_w_m"][0], lm["position_w_m"][2])
        cv2.rectangle(canvas, (lx - 7, lz - 7), (lx + 7, lz + 7), (0, 0, 0), 2)
        cv2.putText(canvas, f"M{mid_str}", (lx + 9, lz + 4), font, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.circle(canvas, bpts[-1], 4, (120, 120, 120), -1, cv2.LINE_AA)
    cv2.circle(canvas, spts[-1], 6, (210, 50, 20), -1, cv2.LINE_AA)

    # Legend inside plot bottom
    ly = plot_y + plot_h + 34
    cv2.line(canvas, (plot_x, ly), (plot_x + 24, ly), (165, 165, 165), 3)
    cv2.putText(canvas, "Baseline VIO", (plot_x + 30, ly + 4), font, 0.40, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.line(canvas, (plot_x + 145, ly), (plot_x + 169, ly), (210, 90, 20), 3)
    cv2.putText(canvas, "SLAM Corrected", (plot_x + 175, ly + 4), font, 0.40, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (plot_x + 305, ly - 5), (plot_x + 315, ly + 5), (0, 0, 0), 2)
    cv2.putText(canvas, "Confirmed Landmark", (plot_x + 322, ly + 4), font, 0.40, (40, 40, 40), 1, cv2.LINE_AA)

    # Right bottom: Telemetry & State Distinction Card
    card_x, card_y, card_w, card_h = 412, 566, 852, 146
    cv2.rectangle(canvas, (card_x, card_y), (card_x + card_w, card_y + card_h), (255, 255, 255), -1)
    cv2.rectangle(canvas, (card_x, card_y), (card_x + card_w, card_y + card_h), (140, 140, 140), 1)

    row = slam_df.iloc[idx]
    t_curr = float(row["timestamp_s"])
    f_idx = int(row["frame_index"])
    total_f = len(slam_df)
    status = str(row["tracking_status"])
    vis_flag = bool(row["marker_visible"])
    corr_ev = str(row["correction_event"])
    corr_mag = float(row["correction_mag_m"])
    cum_corr = int(cum_corrections[idx])

    if corr_ev == "RELOCALIZATION":
        badge_txt, badge_col = "RELOCALIZATION", (220, 130, 0)
    elif vis_flag:
        badge_txt, badge_col = "MARKER VISIBLE", (40, 165, 50)
    else:
        badge_txt, badge_col = "MARKER LOST (VIO)", (40, 50, 220)

    cv2.rectangle(canvas, (card_x + 14, card_y + 12), (card_x + 224, card_y + 44), badge_col, -1)
    cv2.putText(canvas, badge_txt, (card_x + 24, card_y + 34), font, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"Frame: {f_idx} / {total_f - 1}   |   Elapsed Time: {t_curr:6.2f} s   |   Tracking Status: {status}",
        (card_x + 240, card_y + 33),
        font,
        0.50,
        (25, 25, 25),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Correction Event: {corr_ev} (mag: {corr_mag:.4f} m)   |   Cumulative Corrections: {cum_corr}",
        (card_x + 14, card_y + 74),
        font,
        0.50,
        (35, 35, 35),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"SLAM Pos (m): [{float(row['slam_pos_x']):+.3f}, {float(row['slam_pos_y']):+.3f}, {float(row['slam_pos_z']):+.3f}]   |   "
        f"Active ID: {int(row['active_marker_id']) if int(row['active_marker_id']) >= 0 else 'None'}",
        (card_x + 14, card_y + 104),
        font,
        0.48,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Controls: [Space/P] Play/Pause   [R] Restart   [+/-] Speed   [N] Step (paused)   [Q/ESC] Quit",
        (card_x + 14, card_y + 132),
        font,
        0.43,
        (100, 100, 100),
        1,
        cv2.LINE_AA,
    )

    return canvas


def run_demo(results_dir: Path, smoke_test: bool = False) -> None:
    """Load generated SLAM outputs and run interactive OpenCV playback (or smoke test)."""
    slam_csv = results_dir / "slam_trajectory.csv"
    lm_json = results_dir / "landmark_map.json"
    demo_mp4 = results_dir / "slam_demo.mp4"

    for p in (slam_csv, lm_json, demo_mp4):
        if not p.exists():
            raise FileNotFoundError(f"Required demo input missing: {p.resolve()}")

    slam_df = pd.read_csv(slam_csv)
    with open(lm_json, "r", encoding="utf-8") as f:
        landmark_map = json.load(f)

    cap = cv2.VideoCapture(str(demo_mp4))
    if not cap.isOpened():
        raise IOError(f"Failed to open demo video: {demo_mp4.resolve()}")

    frames: List[np.ndarray] = []
    try:
        while True:
            ret, frm = cap.read()
            if not ret or frm is None:
                break
            frames.append(frm)
    finally:
        cap.release()

    n_frames = min(len(frames), len(slam_df))
    if n_frames == 0:
        raise RuntimeError("No frames available to display in demo.")

    slam_df = slam_df.iloc[:n_frames].reset_index(drop=True)
    is_corr = slam_df["correction_event"].isin(["CORRECTION", "RELOCALIZATION"]).to_numpy(dtype=int)
    cum_corr = np.cumsum(is_corr)

    xb, zb = _compute_plot_bounds(
        slam_df["base_pos_x"].to_numpy(dtype=float),
        slam_df["base_pos_z"].to_numpy(dtype=float),
        slam_df["slam_pos_x"].to_numpy(dtype=float),
        slam_df["slam_pos_z"].to_numpy(dtype=float),
        landmark_map,
    )

    if smoke_test:
        for test_idx in (0, n_frames // 2, n_frames - 1):
            out = render_demo_frame(
                frames[test_idx], test_idx, slam_df, landmark_map, cum_corr, xb, zb, True, 1.0
            )
            assert out.shape == (720, 1280, 3)
        print(f"[SMOKE TEST OK] Rendered 3 sample frames from {n_frames} total frames in {results_dir}.")
        return

    timestamps = slam_df["timestamp_s"].to_numpy(dtype=float)
    playing = True
    speed_idx = SPEED_STEPS.index(1.0)
    idx = 0

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    try:
        while True:
            speed = SPEED_STEPS[speed_idx]
            display_img = render_demo_frame(
                frames[idx], idx, slam_df, landmark_map, cum_corr, xb, zb, playing, speed
            )
            cv2.imshow(WINDOW_NAME, display_img)

            if playing and idx < n_frames - 1:
                dt_s = max(0.001, float(timestamps[idx + 1] - timestamps[idx]))
                wait_ms = max(1, min(1500, int(round((dt_s * 1000.0) / speed))))
            else:
                if playing and idx >= n_frames - 1:
                    playing = False
                wait_ms = 30

            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord(" "), ord("p"), ord("P")):
                if idx >= n_frames - 1:
                    idx = 0
                playing = not playing
            elif key in (ord("r"), ord("R")):
                idx = 0
                playing = True
            elif key in (ord("+"), ord("="), ord("]")):
                speed_idx = min(len(SPEED_STEPS) - 1, speed_idx + 1)
            elif key in (ord("-"), ord("[")):
                speed_idx = max(0, speed_idx - 1)
            elif key in (ord("n"), ord("N")) and not playing:
                idx = min(n_frames - 1, idx + 1)
            elif playing and idx < n_frames - 1:
                idx += 1
    finally:
        cv2.destroyAllWindows()


def process_new_zip_isolated(
    zip_path: Path,
    calib_path: Path,
    marker_size: float,
    run_name: str,
    script_dir: Path,
) -> Path:
    """Process a new Sensor Logger ZIP into isolated data/<run_name> and results/<run_name>."""
    extract_dir = script_dir / "data" / run_name
    results_dir = script_dir / "results" / run_name

    print(f"[INFO] Preparing new dataset '{run_name}' into {results_dir}...")
    prepare_dataset(zip_path=zip_path, extract_dir=extract_dir, results_dir=results_dir)
    run_vio_pipeline(
        data_dir=extract_dir,
        sync_csv_path=results_dir / "synchronized_data.csv",
        imu_csv_path=results_dir / "imu_data.csv",
        calib_path=calib_path,
        results_dir=results_dir,
    )
    run_slam_pipeline(
        data_dir=extract_dir,
        sync_csv_path=results_dir / "synchronized_data.csv",
        vio_csv_path=results_dir / "vio_trajectory.csv",
        calib_path=calib_path,
        results_dir=results_dir,
        marker_size=marker_size,
    )
    return results_dir


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="IE415 SLAM - Milestone 7: Offline Interactive SLAM Demonstration",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--results_dir", type=str, default="results", help="Directory containing SLAM outputs.")
    parser.add_argument("--process_zip", type=str, default=None, help="Optional new Sensor Logger ZIP to process into isolated directories.")
    parser.add_argument("--run_name", type=str, default="custom_run", help="Isolated folder name when using --process_zip.")
    parser.add_argument("--calib", type=str, default="calibration/iphone16_sensor_calib.json", help="Calibration file for --process_zip.")
    parser.add_argument("--marker_size", type=float, default=0.093, help="Marker size (m) for --process_zip.")
    parser.add_argument("--smoke-test", action="store_true", help="Render sample frames headlessly and exit.")
    return parser


def main() -> None:
    """Main CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent

    def _res(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (script_dir / path)

    try:
        if args.process_zip:
            target_results = process_new_zip_isolated(
                zip_path=_res(args.process_zip),
                calib_path=_res(args.calib),
                marker_size=args.marker_size,
                run_name=args.run_name,
                script_dir=script_dir,
            )
        else:
            target_results = _res(args.results_dir)

        run_demo(target_results, smoke_test=args.smoke_test)
    except Exception as exc:
        print(f"\n[ERROR] Demo failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
