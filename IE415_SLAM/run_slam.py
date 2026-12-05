"""
==============================================================================
IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors
Milestone 6: Fiducial Landmark Anchoring, Drift Correction & Relocalization
Module: run_slam.py
==============================================================================

Description:
    Combines Milestone 5 baseline VIO (results/vio_trajectory.csv) with ArUco
    fiducial marker observations (DICT_4X4_50, physical side 0.093 m) in the
    timestamped camera frames of data/iphone16_vio/.

    - Establishes a fixed landmark world coordinate frame from the first
      reliable marker observation and maintains a persistent landmark map.
    - Rejects unreliable marker observations via reprojection error, depth
      bounds, and temporal consistency checks.
    - Aligns the baseline VIO trajectory to the landmark frame (with optional
      scale estimation only if sufficient reliable motion supports it).
    - Propagates VIO relative motion during marker absence and applies SE(3)
      drift correction / relocalization when mapped landmarks reappear.
    - Preserves the baseline trajectory and exports comparison plots, summary
      JSON, landmark map, and an annotated demonstration video.

Usage:
    python run_slam.py
    python run_slam.py --marker_size 0.093 --dict DICT_4X4_50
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
from detect_markers import (
    detect_markers_in_frame,
    estimate_marker_poses,
    init_aruco_detector,
)
from run_vio import _blend_rotations, _rotmat_to_quat


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qw, qx, qy, qz] to 3x3 rotation matrix."""
    qw, qx, qy, qz = [float(x) for x in q]
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _make_se3(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build 4x4 SE(3) matrix from 3x3 rotation and 3-vector translation."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r
    mat[:3, 3] = t.reshape(3)
    return mat


def _inv_se3(mat: np.ndarray) -> np.ndarray:
    """Invert a 4x4 SE(3) rigid transformation."""
    r = mat[:3, :3]
    t = mat[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = r.T
    inv[:3, 3] = -r.T @ t
    return inv


def _rot_angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Geodesic angle in degrees between two 3x3 rotation matrices."""
    tr = float(np.clip((np.trace(r_a.T @ r_b) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def _compute_reprojection_error(
    marker_corners: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    marker_size: float,
    k_mat: np.ndarray,
    dist_coeffs: np.ndarray,
) -> float:
    """Compute RMS pixel reprojection error for a single ArUco marker pose."""
    half = float(marker_size) / 2.0
    obj_pts = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float32,
    )
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, k_mat, dist_coeffs)
    proj_2d = proj.reshape(4, 2)
    det_2d = (marker_corners[0] if marker_corners.ndim == 3 else marker_corners).reshape(4, 2)
    return float(np.sqrt(np.mean(np.sum((proj_2d - det_2d) ** 2, axis=1))))


def _plot_trajectory_comparison(
    slam_df: pd.DataFrame,
    landmark_map: Dict[str, Any],
    output_path: Path,
    summary: Dict[str, Any],
) -> None:
    """Render 2-panel comparison PNG: aligned baseline VIO vs landmark-corrected SLAM."""
    w, h = 1440, 740
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    bx = slam_df["base_pos_x"].to_numpy(dtype=float)
    bz = slam_df["base_pos_z"].to_numpy(dtype=float)
    sx = slam_df["slam_pos_x"].to_numpy(dtype=float)
    sz = slam_df["slam_pos_z"].to_numpy(dtype=float)
    ts = slam_df["timestamp_s"].to_numpy(dtype=float)
    res = slam_df["marker_residual_m"].to_numpy(dtype=float)
    corr_events = slam_df["correction_event"].tolist()

    cv2.putText(
        canvas,
        "IE415 SLAM M6 - Baseline VIO vs Landmark-Corrected SLAM",
        (40, 36),
        font,
        0.72,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Landmarks: {len(landmark_map)} | Marker Frames: {summary['marker_detection_frames']} / "
        f"{summary['frames_processed']} ({summary['marker_coverage_pct']:.1f}%) | "
        f"Corrections: {summary['correction_event_count']} | Relocalizations: {summary['relocalization_count']}",
        (40, 62),
        font,
        0.46,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )

    def _bounds(vals: np.ndarray, min_span: float = 0.4) -> Tuple[float, float]:
        finite = vals[np.isfinite(vals)]
        if len(finite) == 0:
            return -0.5, 0.5
        vmin, vmax = float(np.min(finite)), float(np.max(finite))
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
        cv2.putText(canvas, xl, (x0 + bw // 2 - 65, y1 + 38), font, 0.44, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(canvas, yl, (max(8, x0 - 55), y0 - 28), font, 0.42, (30, 30, 30), 1, cv2.LINE_AA)

    def _map(x: float, y: float, box: Tuple[int, int, int, int], xb: Tuple[float, float], yb: Tuple[float, float]) -> Tuple[int, int]:
        x0, y0, bw, bh = box
        return int(round(x0 + (x - xb[0]) / (xb[1] - xb[0]) * bw)), int(round(y0 + bh - (y - yb[0]) / (yb[1] - yb[0]) * bh))

    # Left panel: X-Z comparison in common landmark world frame
    lbox = (80, 125, 580, 520)
    lm_x = [v["position_w_m"][0] for v in landmark_map.values()]
    lm_z = [v["position_w_m"][2] for v in landmark_map.values()]
    xb = _bounds(np.concatenate([bx, sx, np.array(lm_x, dtype=float)]))
    zb = _bounds(np.concatenate([bz, sz, np.array(lm_z, dtype=float)]))
    _draw_panel(lbox, xb, zb, "World X (m)", "Z (m)", "Baseline VIO vs Corrected SLAM (World X-Z)")

    bpts = [_map(bx[i], bz[i], lbox, xb, zb) for i in range(len(bx))]
    spts = [_map(sx[i], sz[i], lbox, xb, zb) for i in range(len(sx))]
    for i in range(1, len(bpts)):
        cv2.line(canvas, bpts[i - 1], bpts[i], (170, 170, 170), 2, cv2.LINE_AA)
    for i in range(1, len(spts)):
        cv2.line(canvas, spts[i - 1], spts[i], (210, 90, 20), 2, cv2.LINE_AA)
        if corr_events[i] in ("CORRECTION", "RELOCALIZATION"):
            cv2.circle(canvas, spts[i], 4, (0, 165, 255), -1, cv2.LINE_AA)

    for mid_str, lm in landmark_map.items():
        lx, lz = _map(lm["position_w_m"][0], lm["position_w_m"][2], lbox, xb, zb)
        cv2.rectangle(canvas, (lx - 7, lz - 7), (lx + 7, lz + 7), (0, 0, 0), 2)
        cv2.putText(canvas, f"M{mid_str}", (lx + 9, lz + 4), font, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.circle(canvas, spts[0], 6, (40, 170, 40), -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (spts[-1][0] - 5, spts[-1][1] - 5), (spts[-1][0] + 5, spts[-1][1] + 5), (30, 30, 220), -1)

    # Right panel: Marker residual over time
    rbox = (780, 125, 590, 520)
    tb = _bounds(ts, min_span=1.0)
    rb = _bounds(res, min_span=0.1)
    rb = (0.0, max(0.1, rb[1]))
    _draw_panel(rbox, tb, rb, "Timestamp (s)", "Res (m)", "Marker-to-Predicted Pose Residual (m)")
    for i in range(len(ts)):
        if np.isfinite(res[i]):
            pt = _map(ts[i], res[i], rbox, tb, rb)
            col = (0, 140, 255) if corr_events[i] in ("CORRECTION", "RELOCALIZATION") else (40, 160, 60)
            cv2.circle(canvas, pt, 3, col, -1, cv2.LINE_AA)

    # Legend
    cv2.line(canvas, (80, 700), (105, 700), (170, 170, 170), 3)
    cv2.putText(canvas, "Baseline VIO (aligned)", (112, 704), font, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.line(canvas, (290, 700), (315, 700), (210, 90, 20), 3)
    cv2.putText(canvas, "SLAM Corrected", (322, 704), font, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (455, 694), (467, 706), (0, 0, 0), 2)
    cv2.putText(canvas, "Landmark", (475, 704), font, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.circle(canvas, (565, 700), 4, (0, 165, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, "Correction/Reloc", (575, 704), font, 0.42, (40, 40, 40), 1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)


def run_slam_pipeline(
    data_dir: Path,
    sync_csv_path: Path,
    vio_csv_path: Path,
    calib_path: Path,
    results_dir: Path,
    dict_name: str = "DICT_4X4_50",
    marker_size: float = 0.093,
    max_reproj_err_px: float = 6.5,
    min_confirm_obs: int = 5,
) -> Dict[str, Any]:
    """Run M6 landmark-anchored SLAM on baseline VIO and synchronized camera frames."""
    k_mat, dist_coeffs, calib_meta = load_calibration(calib_path)
    detector, dictionary, detector_params = init_aruco_detector(dict_name)

    sync_df = pd.read_csv(sync_csv_path)
    vio_df = pd.read_csv(vio_csv_path)
    merged = pd.merge(
        vio_df,
        sync_df[["frame_index", "image_filename"]],
        on="frame_index",
        how="inner",
    ).sort_values("frame_index").reset_index(drop=True)

    camera_dir = data_dir / "Camera"
    if not camera_dir.exists():
        raise FileNotFoundError(f"Camera directory not found: {camera_dir.resolve()}")

    # Pass 1: Detect markers and filter unreliable observations
    frame_detections: List[Dict[str, Any]] = []
    last_seen_marker_pos: Dict[int, Tuple[float, np.ndarray]] = {}
    rejected_count = 0
    raw_marker_obs = 0
    reliable_marker_obs = 0

    for idx, row in merged.iterrows():
        t_curr = float(row["timestamp_s"])
        img_path = camera_dir / str(row["image_filename"])
        img = cv2.imread(str(img_path))
        if img is None:
            frame_detections.append({"img_path": img_path, "raw": [], "reliable": []})
            continue

        corners, ids = detect_markers_in_frame(img, detector, dictionary, detector_params)
        poses = estimate_marker_poses(corners, ids, marker_size, k_mat, dist_coeffs)

        raw_list = []
        rel_list = []
        if ids is not None and len(ids) > 0:
            for i in range(len(ids)):
                mid = int(ids[i][0]) if hasattr(ids[i], "__len__") else int(ids[i])
                pose = poses[i] if i < len(poses) else None
                raw_marker_obs += 1
                if pose is None:
                    rejected_count += 1
                    continue

                reproj_err = _compute_reprojection_error(
                    corners[i], pose["rvec"], pose["tvec"], marker_size, k_mat, dist_coeffs
                )
                t_cm = pose["tvec"].reshape(3)
                r_cm, _ = cv2.Rodrigues(pose["rvec"])
                dist_m = float(np.linalg.norm(t_cm))

                # Rejection gates: reprojection error, depth bounds, temporal consistency
                is_valid = (
                    np.isfinite(reproj_err)
                    and reproj_err <= max_reproj_err_px
                    and 0.05 <= t_cm[2] <= 5.0
                    and np.all(np.isfinite(t_cm))
                )
                if is_valid and mid in last_seen_marker_pos:
                    t_prev, p_prev = last_seen_marker_pos[mid]
                    dt_m = t_curr - t_prev
                    if 0.0 < dt_m <= 0.35:
                        jump = float(np.linalg.norm(t_cm - p_prev))
                        if jump > max(0.35, 3.0 * dt_m):
                            is_valid = False

                entry = {
                    "marker_id": mid,
                    "corners": corners[i],
                    "rvec": pose["rvec"],
                    "tvec": pose["tvec"],
                    "T_cm": _make_se3(r_cm, t_cm),
                    "T_mc": _inv_se3(_make_se3(r_cm, t_cm)),
                    "reproj_err_px": reproj_err,
                    "distance_m": dist_m,
                    "reliable": is_valid,
                }
                raw_list.append(entry)
                if is_valid:
                    reliable_marker_obs += 1
                    last_seen_marker_pos[mid] = (t_curr, t_cm.copy())
                    rel_list.append(entry)
                else:
                    rejected_count += 1

        frame_detections.append({"img_path": img_path, "raw": raw_list, "reliable": rel_list})

    # Find first reliable marker frame to define fixed landmark world frame & VIO alignment
    anchor_idx: Optional[int] = None
    anchor_obs: Optional[Dict[str, Any]] = None
    for idx, det in enumerate(frame_detections):
        if det["reliable"]:
            anchor_idx = idx
            anchor_obs = min(det["reliable"], key=lambda x: x["reproj_err_px"])
            break

    # Extract baseline VIO SE(3) poses
    vio_se3: List[np.ndarray] = []
    for _, row in merged.iterrows():
        r_v = _quat_to_rotmat(np.array([row["qw"], row["qx"], row["qy"], row["qz"]]))
        t_v = np.array([row["pos_x"], row["pos_y"], row["pos_z"]], dtype=np.float64)
        vio_se3.append(_make_se3(r_v, t_v))

    landmark_map: Dict[int, Dict[str, Any]] = {}
    candidate_landmarks: Dict[int, List[Dict[str, Any]]] = {}
    if anchor_idx is not None and anchor_obs is not None:
        anchor_id = anchor_obs["marker_id"]
        landmark_map[anchor_id] = {
            "marker_id": anchor_id,
            "T_wm": np.eye(4, dtype=np.float64),
            "observations": 0,
            "reproj_errors": [],
            "initialized_frame": int(merged["frame_index"].iloc[anchor_idx]),
            "provenance": "anchor_origin",
        }
        T_wc_anchor = anchor_obs["T_mc"]  # Since T_wm0 = I
        T_wv = T_wc_anchor @ _inv_se3(vio_se3[anchor_idx])
    else:
        T_wv = np.eye(4, dtype=np.float64)

    # Align baseline VIO into common world/landmark frame
    aligned_base_se3 = [T_wv @ T_vc for T_vc in vio_se3]

    # Pass 2: Sequential SLAM propagation + drift correction + relocalization
    results_dir.mkdir(parents=True, exist_ok=True)
    first_img = cv2.imread(str(frame_detections[0]["img_path"]))
    img_h, img_w = first_img.shape[:2]
    ts_arr = merged["timestamp_s"].to_numpy(dtype=float)
    dur = float(ts_arr[-1] - ts_arr[0]) if len(ts_arr) > 1 else 1.0
    out_fps = (len(ts_arr) - 1) / dur if dur > 0 and len(ts_arr) > 1 else 26.0

    demo_path = results_dir / "slam_demo.mp4"
    writer = cv2.VideoWriter(
        str(demo_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (img_w, img_h)
    )
    if not writer.isOpened():
        raise IOError(f"Could not open VideoWriter at {demo_path}")

    slam_rows: List[Dict[str, Any]] = []
    T_wc_slam = aligned_base_se3[0].copy()
    frames_since_marker = 0
    in_loss_interval = False
    loss_start_frame: Optional[int] = None
    loss_start_t: Optional[float] = None
    marker_loss_intervals: List[Dict[str, Any]] = []
    correction_mags: List[float] = []
    reloc_count = 0
    corr_count = 0

    try:
        for idx, row in merged.iterrows():
            f_idx = int(row["frame_index"])
            t_curr = float(row["timestamp_s"])
            dt_s = float(row["dt_s"])
            det = frame_detections[idx]
            rel_obs = det["reliable"]

            # Propagate relative VIO motion
            if idx == 0:
                T_pred = aligned_base_se3[0].copy()
            else:
                dT_vio = _inv_se3(aligned_base_se3[idx - 1]) @ aligned_base_se3[idx]
                T_pred = T_wc_slam @ dT_vio

            active_mid = -1
            reproj_err = np.nan
            residual_m = np.nan
            corr_mag_m = 0.0
            corr_event = "NONE"
            status = "PRE_ANCHOR" if (anchor_idx is None or idx < anchor_idx) else "VIO_PROPAGATED"

            if anchor_idx is None or idx < anchor_idx:
                T_wc_slam = T_pred
            elif idx == anchor_idx and anchor_obs is not None:
                T_wc_slam = anchor_obs["T_mc"].copy()
                active_mid = anchor_obs["marker_id"]
                reproj_err = anchor_obs["reproj_err_px"]
                residual_m = float(np.linalg.norm(T_wc_slam[:3, 3] - T_pred[:3, 3]))
                corr_event = "ANCHOR_INIT"
                status = "LANDMARK_LOCKED"
                landmark_map[active_mid]["observations"] += 1
                landmark_map[active_mid]["reproj_errors"].append(reproj_err)
                frames_since_marker = 0
            elif rel_obs:
                # Prefer already-mapped landmarks; otherwise register new landmark from current pose
                mapped_obs = [o for o in rel_obs if o["marker_id"] in landmark_map]
                if mapped_obs:
                    best = min(mapped_obs, key=lambda o: o["reproj_err_px"])
                    mid = best["marker_id"]
                    T_wc_obs = landmark_map[mid]["T_wm"] @ best["T_mc"]
                    residual_m = float(np.linalg.norm(T_wc_obs[:3, 3] - T_pred[:3, 3]))
                    ang_res = _rot_angle_deg(T_wc_obs[:3, :3], T_pred[:3, :3])

                    # SE(3) drift correction (stronger weight when reprojection error is low)
                    w_obs = 0.85 if best["reproj_err_px"] < 4.5 else 0.60
                    r_corr = _blend_rotations(T_pred[:3, :3], T_wc_obs[:3, :3], weight_b=w_obs)
                    t_corr = (1.0 - w_obs) * T_pred[:3, 3] + w_obs * T_wc_obs[:3, 3]
                    T_wc_slam = _make_se3(r_corr, t_corr)
                    corr_mag_m = float(np.linalg.norm(T_wc_slam[:3, 3] - T_pred[:3, 3]))

                    if in_loss_interval:
                        marker_loss_intervals.append({
                            "start_frame": loss_start_frame,
                            "end_frame": f_idx - 1,
                            "start_time_s": round(float(loss_start_t), 4),
                            "end_time_s": round(t_curr, 4),
                            "duration_s": round(t_curr - float(loss_start_t), 4),
                            "missed_frames": frames_since_marker,
                        })
                        in_loss_interval = False
                        if frames_since_marker >= 5 or residual_m >= 0.03:
                            corr_event = "RELOCALIZATION"
                            reloc_count += 1
                        else:
                            corr_event = "CORRECTION"
                        corr_count += 1
                    elif corr_mag_m >= 0.005 or ang_res >= 1.0:
                        corr_event = "CORRECTION"
                        corr_count += 1

                    correction_mags.append(corr_mag_m)
                    active_mid = mid
                    reproj_err = best["reproj_err_px"]
                    status = "LANDMARK_LOCKED"
                    landmark_map[mid]["observations"] += 1
                    landmark_map[mid]["reproj_errors"].append(reproj_err)
                    frames_since_marker = 0

                # Track unconfirmed marker candidates; promote only after min_confirm_obs consistent observations
                for o in rel_obs:
                    cid = o["marker_id"]
                    if cid in landmark_map:
                        continue
                    T_wm_cand = T_wc_slam @ o["T_cm"]
                    cand_list = candidate_landmarks.setdefault(cid, [])
                    cand_list.append({
                        "frame_index": f_idx,
                        "T_wm": T_wm_cand,
                        "pos": T_wm_cand[:3, 3].copy(),
                        "reproj_err_px": o["reproj_err_px"],
                    })
                    if len(cand_list) >= min_confirm_obs:
                        recent_pos = np.array([c["pos"] for c in cand_list[-min_confirm_obs:]])
                        spread = float(np.max(np.linalg.norm(recent_pos - np.mean(recent_pos, axis=0), axis=1)))
                        if spread <= 0.15:
                            landmark_map[cid] = {
                                "marker_id": cid,
                                "T_wm": T_wm_cand,
                                "observations": len(cand_list),
                                "reproj_errors": [c["reproj_err_px"] for c in cand_list],
                                "initialized_frame": f_idx,
                                "provenance": f"confirmed_{min_confirm_obs}_obs",
                            }
                            if active_mid == -1:
                                active_mid = cid
                                reproj_err = o["reproj_err_px"]
                                T_wc_slam = T_pred
                                status = "NEW_LANDMARK_INIT"
                                frames_since_marker = 0
            else:
                T_wc_slam = T_pred
                if not in_loss_interval:
                    in_loss_interval = True
                    loss_start_frame = f_idx
                    loss_start_t = t_curr
                frames_since_marker += 1
                status = "VIO_PROPAGATED"

            base_pos = aligned_base_se3[idx][:3, 3]
            slam_pos = T_wc_slam[:3, 3]
            slam_quat = _rotmat_to_quat(T_wc_slam[:3, :3])

            slam_rows.append({
                "frame_index": f_idx,
                "timestamp_s": round(t_curr, 6),
                "dt_s": round(dt_s, 6),
                "base_pos_x": round(float(base_pos[0]), 6),
                "base_pos_y": round(float(base_pos[1]), 6),
                "base_pos_z": round(float(base_pos[2]), 6),
                "slam_pos_x": round(float(slam_pos[0]), 6),
                "slam_pos_y": round(float(slam_pos[1]), 6),
                "slam_pos_z": round(float(slam_pos[2]), 6),
                "qw": round(float(slam_quat[0]), 6),
                "qx": round(float(slam_quat[1]), 6),
                "qy": round(float(slam_quat[2]), 6),
                "qz": round(float(slam_quat[3]), 6),
                "marker_visible": bool(len(rel_obs) > 0),
                "raw_detections": len(det["raw"]),
                "reliable_detections": len(rel_obs),
                "active_marker_id": active_mid,
                "reproj_err_px": round(float(reproj_err), 3) if np.isfinite(reproj_err) else np.nan,
                "marker_residual_m": round(float(residual_m), 6) if np.isfinite(residual_m) else np.nan,
                "correction_event": corr_event,
                "correction_mag_m": round(float(corr_mag_m), 6),
                "tracking_status": status,
            })

            # Render annotated demo frame
            vis = cv2.imread(str(det["img_path"]))
            for o in det["raw"]:
                pts = (o["corners"][0] if o["corners"].ndim == 3 else o["corners"]).astype(int)
                box_col = (0, 220, 0) if o["reliable"] else (0, 0, 255)
                cv2.polylines(vis, [pts], True, box_col, 2, cv2.LINE_AA)
                if o["reliable"]:
                    cv2.drawFrameAxes(vis, k_mat, dist_coeffs, o["rvec"], o["tvec"], marker_size * 0.5, 2)
                cv2.putText(
                    vis,
                    f"ID {o['marker_id']} ({o['reproj_err_px']:.1f}px)",
                    (int(pts[0][0]), max(78, int(pts[0][1]) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    box_col,
                    2,
                    cv2.LINE_AA,
                )

            overlay = vis.copy()
            cv2.rectangle(overlay, (0, 0), (img_w, 72), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.65, vis, 0.35, 0, vis)
            st_col = (60, 230, 80) if status == "LANDMARK_LOCKED" else ((0, 180, 255) if status == "VIO_PROPAGATED" else (200, 200, 200))
            cv2.putText(
                vis,
                f"M6 SLAM | t={t_curr:6.2f}s | Frame {f_idx} | {status}",
                (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                st_col,
                2,
                cv2.LINE_AA,
            )
            ev_col = (0, 200, 255) if corr_event in ("CORRECTION", "RELOCALIZATION", "ANCHOR_INIT") else (230, 230, 230)
            cv2.putText(
                vis,
                f"Active ID: {active_mid if active_mid >= 0 else 'None'} | Event: {corr_event} | Corr: {corr_mag_m:.3f}m",
                (14, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                ev_col,
                1,
                cv2.LINE_AA,
            )
            writer.write(vis)
    finally:
        writer.release()

    # Close trailing marker-loss interval if ended without marker
    if in_loss_interval and loss_start_frame is not None:
        marker_loss_intervals.append({
            "start_frame": loss_start_frame,
            "end_frame": int(merged["frame_index"].iloc[-1]),
            "start_time_s": round(float(loss_start_t), 4),
            "end_time_s": round(float(merged["timestamp_s"].iloc[-1]), 4),
            "duration_s": round(float(merged["timestamp_s"].iloc[-1]) - float(loss_start_t), 4),
            "missed_frames": frames_since_marker,
        })

    slam_df = pd.DataFrame(slam_rows)
    slam_csv_path = results_dir / "slam_trajectory.csv"
    slam_df.to_csv(slam_csv_path, index=False)

    # Serialize landmark map
    lm_json: Dict[str, Any] = {}
    for mid, lm in sorted(landmark_map.items()):
        t_wm = lm["T_wm"]
        q_wm = _rotmat_to_quat(t_wm[:3, :3])
        errs = lm["reproj_errors"]
        lm_json[str(mid)] = {
            "marker_id": mid,
            "position_w_m": [round(float(x), 6) for x in t_wm[:3, 3]],
            "orientation_w_quat": [round(float(x), 6) for x in q_wm],
            "observations": int(lm["observations"]),
            "mean_reproj_err_px": round(float(np.mean(errs)), 3) if errs else None,
            "initialized_frame": lm["initialized_frame"],
            "provenance": lm["provenance"],
        }
    lm_map_path = results_dir / "landmark_map.json"
    with open(lm_map_path, "w", encoding="utf-8") as f:
        json.dump(lm_json, f, indent=2)

    # Compute baseline vs corrected trajectory metrics in common world frame
    b_pos = slam_df[["base_pos_x", "base_pos_y", "base_pos_z"]].to_numpy(dtype=float)
    s_pos = slam_df[["slam_pos_x", "slam_pos_y", "slam_pos_z"]].to_numpy(dtype=float)
    base_len = float(np.sum(np.linalg.norm(np.diff(b_pos, axis=0), axis=1)))
    slam_len = float(np.sum(np.linalg.norm(np.diff(s_pos, axis=0), axis=1)))
    base_disp = float(np.linalg.norm(b_pos[-1] - b_pos[0]))
    slam_disp = float(np.linalg.norm(s_pos[-1] - s_pos[0]))
    marker_frames = int(slam_df["marker_visible"].sum())
    res_vals = slam_df["marker_residual_m"].dropna().to_numpy(dtype=float)

    unconfirmed_summary = {
        str(cid): {
            "marker_id": cid,
            "observations": len(cands),
            "frames": [c["frame_index"] for c in cands],
            "status": "unconfirmed",
        }
        for cid, cands in sorted(candidate_landmarks.items())
        if cid not in landmark_map
    }

    summary: Dict[str, Any] = {
        "frames_processed": int(len(slam_df)),
        "dictionary": dict_name,
        "marker_size_m": marker_size,
        "min_confirm_obs": min_confirm_obs,
        "calibration_file": str(calib_path),
        "calibration_rms_px": calib_meta.get("rms_reprojection_error"),
        "raw_marker_observations": raw_marker_obs,
        "reliable_marker_observations": reliable_marker_obs,
        "rejected_marker_observations": rejected_count,
        "marker_detection_frames": marker_frames,
        "marker_coverage_pct": round((marker_frames / len(slam_df) * 100.0) if len(slam_df) > 0 else 0.0, 2),
        "unique_landmarks": sorted(list(landmark_map.keys())),
        "unconfirmed_marker_candidates": unconfirmed_summary,
        "correction_event_count": corr_count,
        "relocalization_count": reloc_count,
        "mean_correction_mag_m": round(float(np.mean(correction_mags)), 6) if correction_mags else 0.0,
        "max_correction_mag_m": round(float(np.max(correction_mags)), 6) if correction_mags else 0.0,
        "mean_marker_residual_m": round(float(np.mean(res_vals)), 6) if len(res_vals) > 0 else None,
        "max_marker_residual_m": round(float(np.max(res_vals)), 6) if len(res_vals) > 0 else None,
        "marker_loss_intervals_count": len(marker_loss_intervals),
        "marker_loss_intervals": marker_loss_intervals,
        "baseline_aligned_metrics": {
            "path_length_m": round(base_len, 4),
            "net_displacement_m": round(base_disp, 4),
            "final_position_m": [round(float(x), 4) for x in b_pos[-1]],
        },
        "slam_corrected_metrics": {
            "path_length_m": round(slam_len, 4),
            "net_displacement_m": round(slam_disp, 4),
            "final_position_m": [round(float(x), 4) for x in s_pos[-1]],
        },
        "limitations": {
            "calibration_quality": f"Calibration RMS is {calib_meta.get('rms_reprojection_error', 0):.3f} px (>1.0 px); marker poses and residuals are affected.",
            "extrinsics": "Baseline VIO used assumed R_cam_imu = diag(1, -1, -1) and zero lever arm.",
            "scale": "Baseline VIO metric scale is unobservable; scale_applied=1.0 without independent ground-truth validation.",
        },
        "outputs": {
            "slam_trajectory_csv": str(slam_csv_path),
            "landmark_map_json": str(lm_map_path),
            "trajectory_comparison_png": str(results_dir / "trajectory_comparison.png"),
            "slam_demo_mp4": str(demo_path),
            "slam_summary_json": str(results_dir / "slam_summary.json"),
        },
    }

    _plot_trajectory_comparison(slam_df, lm_json, results_dir / "trajectory_comparison.png", summary)
    with open(results_dir / "slam_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="IE415 SLAM - Milestone 6: Landmark-Anchored Drift Correction & Relocalization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_dir", type=str, default="data/iphone16_vio")
    parser.add_argument("--sync_csv", type=str, default="results/synchronized_data.csv")
    parser.add_argument("--vio_csv", type=str, default="results/vio_trajectory.csv")
    parser.add_argument("--calib", type=str, default="calibration/iphone16_sensor_calib.json")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--dict", type=str, default="DICT_4X4_50")
    parser.add_argument("--marker_size", type=float, default=0.093)
    parser.add_argument("--max_reproj_err", type=float, default=6.5)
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
        summary = run_slam_pipeline(
            data_dir=_res(args.data_dir),
            sync_csv_path=_res(args.sync_csv),
            vio_csv_path=_res(args.vio_csv),
            calib_path=_res(args.calib),
            results_dir=_res(args.results_dir),
            dict_name=args.dict,
            marker_size=args.marker_size,
            max_reproj_err_px=args.max_reproj_err,
        )
        print("\n" + "=" * 65)
        print("  IE415 SLAM - MILESTONE 6 LANDMARK SLAM COMPLETE")
        print("=" * 65)
        print(f"  Frames processed    : {summary['frames_processed']}")
        print(f"  Marker frames       : {summary['marker_detection_frames']} ({summary['marker_coverage_pct']:.2f}%)")
        print(f"  Unique landmarks    : {summary['unique_landmarks']}")
        print(f"  Correction events   : {summary['correction_event_count']} (Relocalizations: {summary['relocalization_count']})")
        print(f"  Loss intervals      : {summary['marker_loss_intervals_count']}")
        print(f"  Baseline path/disp  : {summary['baseline_aligned_metrics']['path_length_m']} / {summary['baseline_aligned_metrics']['net_displacement_m']} m")
        print(f"  SLAM path/disp      : {summary['slam_corrected_metrics']['path_length_m']} / {summary['slam_corrected_metrics']['net_displacement_m']} m")
        print(f"  Summary JSON        : {summary['outputs']['slam_summary_json']}")
        print("=" * 65 + "\n")
    except Exception as exc:
        print(f"\n[ERROR] M6 SLAM failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

