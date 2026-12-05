"""
==============================================================================
IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors
Milestone 5: Continuous Visual-Inertial Trajectory Estimation (Offline VIO)
Module: run_vio.py
==============================================================================

Description:
    Lightweight offline Visual-Inertial Odometry (VIO) prototype using only
    OpenCV and NumPy/Pandas. Combines Shi-Tomasi + Lucas-Kanade feature
    tracking and RANSAC Essential-matrix pose estimation with full-rate
    gyroscope and linear-acceleration integration using actual timestamps.

    Assumptions & Limitations:
      - Assumes fixed camera-to-IMU rotation R_cam_imu = diag(1, -1, -1)
        (iOS portrait rear-camera to device-IMU axes) and zero lever arm.
      - Monocular visual translation has unobservable metric scale; step scale
        is loosely coupled from gravity-removed accelerometer integration and
        should not be treated as calibrated metric ground truth.
      - No ArUco landmark / loop-closure corrections are applied (reserved for M6).

Usage:
    python run_vio.py
    python run_vio.py --calib calibration/iphone16_sensor_calib.json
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

from calibrate_camera import load_calibration

# Assumed iOS portrait rear-camera <-> device-IMU rotation:
# Device +X right -> Cam +X right; Device +Y up -> Cam -Y down; Device +Z out -> Cam -Z forward
R_CAM_IMU_ASSUMED = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def _rotmat_to_quat(r: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [qw, qx, qy, qz]."""
    tr = float(np.trace(r))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    return q / max(1e-12, float(np.linalg.norm(q)))


def _blend_rotations(r_a: np.ndarray, r_b: np.ndarray, weight_b: float) -> np.ndarray:
    """Blend two 3x3 rotation matrices on SO(3) via Rodrigues tangent-space interpolation."""
    r_rel = r_a.T @ r_b
    rvec, _ = cv2.Rodrigues(r_rel)
    r_step, _ = cv2.Rodrigues(rvec * float(np.clip(weight_b, 0.0, 1.0)))
    return r_a @ r_step


def estimate_initial_biases(
    imu_df: pd.DataFrame,
    gyro_thresh: float = 0.08,
    acc_thresh: float = 0.35,
    min_samples: int = 15,
) -> Tuple[np.ndarray, np.ndarray, bool, int]:
    """
    Estimate initial gyroscope and linear-acceleration biases from stationary samples.
    """
    gyro = imu_df[["gyro_x", "gyro_y", "gyro_z"]].to_numpy(dtype=np.float64)
    acc = imu_df[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=np.float64)

    gyro_norm = np.linalg.norm(gyro, axis=1)
    acc_norm = np.linalg.norm(acc, axis=1)
    stationary_mask = (gyro_norm < gyro_thresh) & (acc_norm < acc_thresh)

    # Prefer contiguous stationary prefix if available, else all stationary samples
    count = int(np.sum(stationary_mask))
    if count >= min_samples:
        bg = np.mean(gyro[stationary_mask], axis=0)
        ba = np.mean(acc[stationary_mask], axis=0)
        return bg, ba, True, count

    return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), False, count


def integrate_imu_interval(
    imu_t: np.ndarray,
    gyro_cam: np.ndarray,
    acc_cam: np.ndarray,
    t0: float,
    t1: float,
    r_wc_prev: np.ndarray,
    vel_w_prev: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]:
    """
    Integrate bias-corrected gyroscope and linear acceleration over [t0, t1].

    Returns:
        (delta_r_cam, delta_p_w, vel_w_new, samples_used, imu_available)
    """
    if t1 <= t0:
        return np.eye(3, dtype=np.float64), np.zeros(3), vel_w_prev.copy(), 0, False

    in_span = (imu_t >= imu_t[0]) & (imu_t <= imu_t[-1])
    if t1 < imu_t[0] or t0 > imu_t[-1]:
        return np.eye(3, dtype=np.float64), vel_w_prev * (t1 - t0), vel_w_prev * 0.9, 0, False

    idx = np.where((imu_t >= t0) & (imu_t <= t1))[0]
    if len(idx) == 0:
        # Interpolate midpoint if interval falls between two IMU samples
        t_mid = 0.5 * (t0 + t1)
        if t_mid < imu_t[0] or t_mid > imu_t[-1]:
            return np.eye(3, dtype=np.float64), np.zeros(3), vel_w_prev * 0.9, 0, False
        dt = t1 - t0
        w_mid = np.array([np.interp(t_mid, imu_t, gyro_cam[:, j]) for j in range(3)])
        a_mid = np.array([np.interp(t_mid, imu_t, acc_cam[:, j]) for j in range(3)])
        dr, _ = cv2.Rodrigues(w_mid * dt)
        a_w = r_wc_prev @ a_mid
        dp = vel_w_prev * dt + 0.5 * a_w * (dt ** 2)
        vel_new = vel_w_prev + a_w * dt
        return dr, dp, vel_new, 1, True

    # Build sub-grid [t0, imu_t[idx...], t1]
    t_sub = np.concatenate(([t0], imu_t[idx], [t1]))
    w_sub = np.column_stack([np.interp(t_sub, imu_t, gyro_cam[:, j]) for j in range(3)])
    a_sub = np.column_stack([np.interp(t_sub, imu_t, acc_cam[:, j]) for j in range(3)])

    r_rel = np.eye(3, dtype=np.float64)
    r_curr = r_wc_prev.copy()
    vel = vel_w_prev.copy()
    dp = np.zeros(3, dtype=np.float64)

    for k in range(len(t_sub) - 1):
        dt = float(t_sub[k + 1] - t_sub[k])
        if dt <= 1e-9:
            continue
        w_mid = 0.5 * (w_sub[k] + w_sub[k + 1])
        a_mid = 0.5 * (a_sub[k] + a_sub[k + 1])
        dr_step, _ = cv2.Rodrigues(w_mid * dt)
        r_rel = r_rel @ dr_step
        r_mid = r_curr @ dr_step
        a_w = 0.5 * (r_curr @ a_mid + r_mid @ a_mid)

        # Mild velocity damping to bound pure inertial drift during long visual gaps
        dp += vel * dt + 0.5 * a_w * (dt ** 2)
        vel = (vel + a_w * dt) * 0.995
        r_curr = r_mid

    # Zero-velocity update when IMU segment is nearly stationary
    if np.mean(np.linalg.norm(w_sub, axis=1)) < 0.05 and np.mean(np.linalg.norm(a_sub, axis=1)) < 0.25:
        vel *= 0.2

    return r_rel, dp, vel, int(len(idx)), True


def _plot_vio_trajectory(traj_df: pd.DataFrame, output_path: Path, summary: Dict[str, Any]) -> None:
    """Render a 2-panel VIO trajectory PNG using OpenCV (no extra dependencies)."""
    w, h = 1400, 720
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    px = traj_df["pos_x"].to_numpy(dtype=float)
    pz = traj_df["pos_z"].to_numpy(dtype=float)
    ts = traj_df["timestamp_s"].to_numpy(dtype=float)
    conf = traj_df["confidence"].to_numpy(dtype=float)
    statuses = traj_df["tracking_status"].tolist()

    cv2.putText(
        canvas,
        "IE415 SLAM M5 - Continuous VIO Trajectory (No Landmark Correction)",
        (40, 36),
        font,
        0.72,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Frames: {len(traj_df)} | Duration: {ts[-1] - ts[0]:.2f}s | "
        f"Tracking OK/Degraded: {summary['tracking_coverage_pct']:.1f}% | "
        f"Path Length: {summary['trajectory_length_m']:.2f} m (approx. scale)",
        (40, 62),
        font,
        0.46,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )

    def _bounds(vals: np.ndarray, min_span: float = 0.4) -> Tuple[float, float]:
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        span = vmax - vmin
        if span < min_span:
            c = 0.5 * (vmin + vmax)
            return c - 0.5 * min_span, c + 0.5 * min_span
        pad = 0.12 * span
        return vmin - pad, vmax + pad

    def _draw_panel(box: Tuple[int, int, int, int], xb: Tuple[float, float], yb: Tuple[float, float],
                    xl: str, yl: str, title: str) -> None:
        x0, y0, bw, bh = box
        x1, y1 = x0 + bw, y0 + bh
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (250, 250, 250), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (90, 90, 90), 1)
        for i in range(6):
            f = i / 5.0
            gx, gy = int(round(x0 + f * bw)), int(round(y1 - f * bh))
            if 0 < i < 5:
                cv2.line(canvas, (gx, y0), (gx, y1), (225, 225, 225), 1)
                cv2.line(canvas, (x0, gy), (x1, gy), (225, 225, 225), 1)
            cv2.putText(canvas, f"{xb[0] + f * (xb[1] - xb[0]):.2f}", (gx - 18, y1 + 18), font, 0.38, (60, 60, 60), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{yb[0] + f * (yb[1] - yb[0]):.2f}", (x0 - 48, gy + 4), font, 0.38, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(canvas, title, (x0 + 8, y0 - 10), font, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(canvas, xl, (x0 + bw // 2 - 55, y1 + 38), font, 0.44, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(canvas, yl, (max(8, x0 - 55), y0 - 28), font, 0.42, (30, 30, 30), 1, cv2.LINE_AA)

    def _map(x: float, y: float, box: Tuple[int, int, int, int], xb: Tuple[float, float], yb: Tuple[float, float]) -> Tuple[int, int]:
        x0, y0, bw, bh = box
        return int(round(x0 + (x - xb[0]) / (xb[1] - xb[0]) * bw)), int(round(y0 + bh - (y - yb[0]) / (yb[1] - yb[0]) * bh))

    # Left panel: Top-down X-Z
    lbox = (80, 125, 560, 520)
    xb, zb = _bounds(px), _bounds(pz)
    _draw_panel(lbox, xb, zb, "X (m, approx.)", "Z (m)", "Top-Down VIO Trajectory (X-Z Plane)")
    pts = [_map(px[i], pz[i], lbox, xb, zb) for i in range(len(px))]
    for i in range(1, len(pts)):
        col = (30, 150, 40) if statuses[i] == "OK" else ((0, 165, 255) if statuses[i] == "DEGRADED" else (40, 40, 220))
        cv2.line(canvas, pts[i - 1], pts[i], col, 2, cv2.LINE_AA)
    cv2.circle(canvas, pts[0], 6, (0, 180, 0), -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (pts[-1][0] - 5, pts[-1][1] - 5), (pts[-1][0] + 5, pts[-1][1] + 5), (0, 0, 220), -1)

    # Right panel: Confidence over time
    rbox = (760, 125, 580, 520)
    tb, cb = _bounds(ts, min_span=1.0), (0.0, 1.05)
    _draw_panel(rbox, tb, cb, "Timestamp (s)", "Conf", "Tracking Confidence Over Time")
    cpts = [_map(ts[i], conf[i], rbox, tb, cb) for i in range(len(ts))]
    for i in range(1, len(cpts)):
        cv2.line(canvas, cpts[i - 1], cpts[i], (200, 90, 20), 2, cv2.LINE_AA)

    # Legend
    cv2.line(canvas, (80, 690), (105, 690), (30, 150, 40), 3)
    cv2.putText(canvas, "OK", (112, 694), font, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.line(canvas, (155, 690), (180, 690), (0, 165, 255), 3)
    cv2.putText(canvas, "DEGRADED", (187, 694), font, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.line(canvas, (280, 690), (305, 690), (40, 40, 220), 3)
    cv2.putText(canvas, "IMU_ONLY", (312, 694), font, 0.42, (40, 40, 40), 1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)


def run_vio_pipeline(
    data_dir: Path,
    sync_csv_path: Path,
    imu_csv_path: Path,
    calib_path: Path,
    results_dir: Path,
) -> Dict[str, Any]:
    """Run offline visual-inertial trajectory estimation on synchronized Sensor Logger data."""
    k_mat, dist_coeffs, calib_meta = load_calibration(calib_path)
    sync_df = pd.read_csv(sync_csv_path)
    imu_df = pd.read_csv(imu_csv_path)

    camera_dir = data_dir / "Camera"
    if not camera_dir.exists():
        raise FileNotFoundError(f"Camera directory not found: {camera_dir.resolve()}")

    # Estimate initial biases from stationary IMU samples
    bg, ba, bias_est, stat_count = estimate_initial_biases(imu_df)

    imu_t = imu_df["timestamp_s"].to_numpy(dtype=np.float64)
    gyro_raw = imu_df[["gyro_x", "gyro_y", "gyro_z"]].to_numpy(dtype=np.float64) - bg
    acc_raw = imu_df[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=np.float64) - ba

    # Transform IMU vectors into assumed camera frame
    gyro_cam = (R_CAM_IMU_ASSUMED @ gyro_raw.T).T
    acc_cam = (R_CAM_IMU_ASSUMED @ acc_raw.T).T

    # State initialization
    r_wc = np.eye(3, dtype=np.float64)
    pos_w = np.zeros(3, dtype=np.float64)
    vel_w = np.zeros(3, dtype=np.float64)

    prev_gray: Optional[np.ndarray] = None
    prev_pts: Optional[np.ndarray] = None
    prev_t: Optional[float] = None

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    feature_params = dict(maxCorners=300, qualityLevel=0.01, minDistance=16, blockSize=7)

    # Prepare video writer from first readable image
    first_img_path = camera_dir / str(sync_df["image_filename"].iloc[0])
    first_img = cv2.imread(str(first_img_path))
    if first_img is None:
        raise IOError(f"Cannot read first image: {first_img_path}")
    img_h, img_w = first_img.shape[:2]

    cam_ts = sync_df["timestamp_s"].to_numpy(dtype=np.float64)
    dur = float(cam_ts[-1] - cam_ts[0]) if len(cam_ts) > 1 else 1.0
    out_fps = (len(cam_ts) - 1) / dur if dur > 0 and len(cam_ts) > 1 else 26.0

    results_dir.mkdir(parents=True, exist_ok=True)
    video_out_path = results_dir / "vio_tracking.mp4"
    writer = cv2.VideoWriter(
        str(video_out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (img_w, img_h)
    )
    if not writer.isOpened():
        raise IOError(f"Could not open VideoWriter at {video_out_path}")

    rows: List[Dict[str, Any]] = []
    try:
        for idx, row in sync_df.iterrows():
            img_name = str(row["image_filename"])
            t_curr = float(row["timestamp_s"])
            dt_s = float(row["dt_s"])
            frame = cv2.imread(str(camera_dir / img_name))
            if frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            vis = frame.copy()

            tracked_count = 0
            inliers_count = 0
            imu_samples_used = 0
            imu_avail = False
            status = "INIT"
            confidence = 1.0

            if prev_gray is None or prev_t is None:
                prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **feature_params)
                tracked_count = 0 if prev_pts is None else len(prev_pts)
                status = "OK" if tracked_count >= 20 else "DEGRADED"
                confidence = min(1.0, tracked_count / 150.0)
                if prev_pts is not None:
                    for pt in prev_pts.reshape(-1, 2):
                        cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, (0, 255, 0), -1, cv2.LINE_AA)
            else:
                # 1. Integrate full-rate IMU between prev_t and t_curr
                dr_imu, dp_imu, vel_new, imu_samples_used, imu_avail = integrate_imu_interval(
                    imu_t, gyro_cam, acc_cam, prev_t, t_curr, r_wc, vel_w
                )

                # 2. Track visual features
                good_prev = np.empty((0, 2), dtype=np.float32)
                good_curr = np.empty((0, 2), dtype=np.float32)
                if prev_pts is not None and len(prev_pts) >= 8:
                    next_pts, st, _err = cv2.calcOpticalFlowPyrLK(
                        prev_gray, gray, prev_pts, None, **lk_params
                    )
                    if next_pts is not None and st is not None:
                        mask = st.reshape(-1) == 1
                        good_prev = prev_pts.reshape(-1, 2)[mask]
                        good_curr = next_pts.reshape(-1, 2)[mask]
                tracked_count = len(good_curr)

                # 3. Geometric relative motion via Essential Matrix + recoverPose
                vis_ok = False
                r_vis = np.eye(3, dtype=np.float64)
                t_vis_unit = np.zeros(3, dtype=np.float64)
                inlier_mask = np.zeros(tracked_count, dtype=bool)

                if tracked_count >= 15 and dt_s <= 0.5:
                    u_prev = cv2.undistortPoints(
                        good_prev.reshape(-1, 1, 2), k_mat, dist_coeffs, P=k_mat
                    ).reshape(-1, 2)
                    u_curr = cv2.undistortPoints(
                        good_curr.reshape(-1, 1, 2), k_mat, dist_coeffs, P=k_mat
                    ).reshape(-1, 2)

                    # Skip Essential matrix if scene is nearly stationary (tiny pixel parallax)
                    median_flow = float(np.median(np.linalg.norm(good_curr - good_prev, axis=1)))
                    if median_flow >= 0.4:
                        e_mat, e_mask = cv2.findEssentialMat(
                            u_prev, u_curr, k_mat, method=cv2.RANSAC, prob=0.999, threshold=1.5
                        )
                        if e_mat is not None and e_mat.shape == (3, 3):
                            inliers_count, r_rec, t_rec, p_mask = cv2.recoverPose(
                                e_mat, u_prev, u_curr, k_mat, mask=e_mask
                            )
                            if inliers_count >= 12:
                                vis_ok = True
                                r_vis = r_rec.T  # camera_curr -> camera_prev
                                t_vis_unit = (-r_rec.T @ t_rec).reshape(3)
                                inlier_mask = p_mask.reshape(-1) > 0

                # 4. Fuse IMU and Visual updates
                if vis_ok and imu_avail:
                    r_wc = _blend_rotations(r_wc @ dr_imu, r_wc @ r_vis, weight_b=0.25)
                    imu_step = float(np.linalg.norm(dp_imu))
                    step_scale = float(np.clip(imu_step, 0.0, 0.25))
                    vis_disp = (r_wc @ t_vis_unit) * step_scale
                    pos_w = pos_w + 0.5 * dp_imu + 0.5 * vis_disp
                    vel_w = vel_new
                    status = "OK" if inliers_count >= 25 else "DEGRADED"
                    confidence = float(np.clip(inliers_count / 80.0, 0.25, 1.0))
                elif imu_avail:
                    r_wc = r_wc @ dr_imu
                    pos_w = pos_w + dp_imu
                    vel_w = vel_new
                    status = "IMU_ONLY" if tracked_count < 15 or dt_s > 0.5 else "DEGRADED"
                    confidence = 0.35 if status == "DEGRADED" else 0.20
                elif vis_ok:
                    r_wc = r_wc @ r_vis
                    pos_w = pos_w + (r_wc @ t_vis_unit) * 0.01
                    status = "DEGRADED"
                    confidence = 0.25
                else:
                    status = "LOST"
                    confidence = 0.0

                # Draw tracked features and motion trails
                for j, (pt_c, pt_p) in enumerate(zip(good_curr, good_prev)):
                    color = (0, 220, 0) if (vis_ok and inlier_mask[j]) else (0, 215, 255)
                    cv2.line(vis, (int(pt_p[0]), int(pt_p[1])), (int(pt_c[0]), int(pt_c[1])), color, 1, cv2.LINE_AA)
                    cv2.circle(vis, (int(pt_c[0]), int(pt_c[1])), 3, color, -1, cv2.LINE_AA)

                # Replenish features when count drops
                if tracked_count < 140:
                    new_pts = cv2.goodFeaturesToTrack(gray, mask=None, **feature_params)
                    if new_pts is not None:
                        prev_pts = new_pts
                    else:
                        prev_pts = good_curr.reshape(-1, 1, 2) if tracked_count > 0 else None
                else:
                    prev_pts = good_curr.reshape(-1, 1, 2)

            prev_gray = gray
            prev_t = t_curr

            quat = _rotmat_to_quat(r_wc)
            rows.append({
                "frame_index": int(row["frame_index"]),
                "timestamp_s": round(t_curr, 6),
                "dt_s": round(dt_s, 6),
                "pos_x": round(float(pos_w[0]), 6),
                "pos_y": round(float(pos_w[1]), 6),
                "pos_z": round(float(pos_w[2]), 6),
                "vel_x": round(float(vel_w[0]), 6),
                "vel_y": round(float(vel_w[1]), 6),
                "vel_z": round(float(vel_w[2]), 6),
                "qw": round(float(quat[0]), 6),
                "qx": round(float(quat[1]), 6),
                "qy": round(float(quat[2]), 6),
                "qz": round(float(quat[3]), 6),
                "tracked_features": int(tracked_count),
                "pose_inliers": int(inliers_count),
                "tracking_status": status,
                "confidence": round(confidence, 3),
                "imu_samples_used": int(imu_samples_used),
                "imu_available": bool(imu_avail),
            })

            # Render HUD overlay
            overlay = vis.copy()
            cv2.rectangle(overlay, (0, 0), (img_w, 68), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.65, vis, 0.35, 0, vis)
            hud_color = (60, 230, 80) if status == "OK" else ((0, 200, 255) if status == "DEGRADED" else (60, 60, 240))
            cv2.putText(
                vis,
                f"M5 VIO | t={t_curr:6.2f}s | Frame {int(row['frame_index'])} | Status: {status}",
                (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                hud_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                f"Features: {tracked_count} | Inliers: {inliers_count} | Conf: {confidence:.2f} | IMU: {imu_samples_used}",
                (14, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
            writer.write(vis)
    finally:
        writer.release()

    traj_df = pd.DataFrame(rows)
    traj_csv_path = results_dir / "vio_trajectory.csv"
    traj_df.to_csv(traj_csv_path, index=False)

    pos_arr = traj_df[["pos_x", "pos_y", "pos_z"]].to_numpy(dtype=float)
    diffs = np.diff(pos_arr, axis=0) if len(pos_arr) > 1 else np.zeros((0, 3))
    path_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
    net_disp = float(np.linalg.norm(pos_arr[-1] - pos_arr[0])) if len(pos_arr) > 1 else 0.0

    status_counts = traj_df["tracking_status"].value_counts().to_dict()
    valid_frames = int(status_counts.get("OK", 0) + status_counts.get("DEGRADED", 0))
    coverage_pct = (valid_frames / len(traj_df) * 100.0) if len(traj_df) > 0 else 0.0

    summary: Dict[str, Any] = {
        "calibration_file": str(calib_path),
        "calibration_rms_px": calib_meta.get("rms_reprojection_error"),
        "image_resolution_px": [img_w, img_h],
        "frames_processed": int(len(traj_df)),
        "tracking_status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "tracking_coverage_pct": round(coverage_pct, 2),
        "mean_tracked_features": round(float(traj_df["tracked_features"].mean()), 2),
        "mean_pose_inliers": round(float(traj_df["pose_inliers"].mean()), 2),
        "initial_bias_estimation": {
            "estimated": bias_est,
            "stationary_samples": stat_count,
            "gyro_bias_rad_s": [round(float(x), 6) for x in bg],
            "acc_bias_m_s2": [round(float(x), 6) for x in ba],
        },
        "trajectory_length_m": round(path_len, 4),
        "net_displacement_m": round(net_disp, 4),
        "final_position_m": [round(float(x), 4) for x in pos_arr[-1]],
        "assumptions": {
            "camera_imu_extrinsic_rotation": "R_cam_imu = diag(1, -1, -1) (assumed iOS portrait rear camera)",
            "camera_imu_lever_arm_m": [0.0, 0.0, 0.0],
            "scale_observability": "Monocular scale is unobservable; step scale loosely coupled from gravity-removed accelerometer integration.",
            "landmark_correction": "None (baseline VIO before M6 ArUco anchors).",
        },
        "outputs": {
            "trajectory_csv": str(traj_csv_path),
            "trajectory_png": str(results_dir / "vio_trajectory.png"),
            "tracking_mp4": str(video_out_path),
            "summary_json": str(results_dir / "vio_summary.json"),
        },
    }

    _plot_vio_trajectory(traj_df, results_dir / "vio_trajectory.png", summary)
    with open(results_dir / "vio_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="IE415 SLAM - Milestone 5: Offline Continuous VIO Trajectory Estimation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_dir", type=str, default="data/iphone16_vio")
    parser.add_argument("--sync_csv", type=str, default="results/synchronized_data.csv")
    parser.add_argument("--imu_csv", type=str, default="results/imu_data.csv")
    parser.add_argument("--calib", type=str, default="calibration/iphone16_sensor_calib.json")
    parser.add_argument("--results_dir", type=str, default="results")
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
        summary = run_vio_pipeline(
            data_dir=_res(args.data_dir),
            sync_csv_path=_res(args.sync_csv),
            imu_csv_path=_res(args.imu_csv),
            calib_path=_res(args.calib),
            results_dir=_res(args.results_dir),
        )
        print("\n" + "=" * 65)
        print("  IE415 SLAM - MILESTONE 5 VIO TRAJECTORY COMPLETE")
        print("=" * 65)
        print(f"  Frames processed  : {summary['frames_processed']}")
        print(f"  Status counts     : {summary['tracking_status_counts']}")
        print(f"  Tracking coverage : {summary['tracking_coverage_pct']:.2f}%")
        print(f"  Mean features/inl.: {summary['mean_tracked_features']} / {summary['mean_pose_inliers']}")
        print(f"  Path length (est.): {summary['trajectory_length_m']:.4f} m")
        print(f"  Net displacement  : {summary['net_displacement_m']:.4f} m")
        print(f"  Summary JSON      : {summary['outputs']['summary_json']}")
        print("=" * 65 + "\n")
    except Exception as exc:
        print(f"\n[ERROR] VIO estimation failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

