"""
==============================================================================
IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors
Milestone 2: Automated Unit Tests for Calibration, 3D Pose & Trajectory Plot
Module: tests/test_milestone2.py
==============================================================================
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from calibrate_camera import (
    calibrate_camera_from_frames,
    detect_checkerboard_corners,
    load_calibration,
    save_calibration,
)
from detect_markers import (
    POSE_CSV_COLUMNS,
    detect_markers_in_frame,
    estimate_marker_poses,
    extract_marker_observations,
    init_aruco_detector,
    render_annotations,
)
from generate_checkerboard import generate_checkerboard_image
from generate_markers import generate_single_marker, get_aruco_dictionary
from plot_trajectory import _split_contiguous_segments, generate_trajectory_plot


class TestMilestone2(unittest.TestCase):
    """Unit tests for Milestone 2 calibration, 3D pose estimation, and trajectory plotting."""

    def test_checkerboard_generation_and_detection(self):
        img, w, h = generate_checkerboard_image(cols=9, rows=6, square_size_mm=25.0, dpi=150)
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)
        found, corners = detect_checkerboard_corners(img, cols=9, rows=6)
        self.assertTrue(found)
        self.assertIsNotNone(corners)
        self.assertEqual(corners.reshape(-1, 2).shape, (54, 2))

    def test_calibration_roundtrip_synthetic_views(self):
        board_img, bw, bh = generate_checkerboard_image(cols=7, rows=5, square_size_mm=25.0, dpi=120)
        w, h = 800, 600
        k_true = np.array([[700.0, 0.0, w / 2.0], [0.0, 700.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        src_pts = np.float32([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]])

        # Warp the checkerboard into 6 distinct perspective views
        dst_configs = [
            np.float32([[120, 90], [660, 110], [640, 490], [140, 480]]),
            np.float32([[160, 70], [690, 130], [620, 510], [110, 450]]),
            np.float32([[100, 120], [630, 80], [680, 470], [150, 510]]),
            np.float32([[140, 100], [650, 100], [670, 500], [120, 500]]),
            np.float32([[180, 80], [640, 120], [610, 480], [160, 440]]),
            np.float32([[110, 90], [670, 95], [630, 460], [130, 470]]),
        ]
        frames = []
        for idx, dst_pts in enumerate(dst_configs):
            mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(board_img, mat, (w, h), borderValue=255)
            bgr = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
            frames.append((f"view_{idx}.png", bgr))

        calib = calibrate_camera_from_frames(frames, cols=7, rows=5, square_size=0.025)
        self.assertGreaterEqual(calib["frames_used"], 5)
        self.assertLess(calib["rms_reprojection_error"], 5.0)

        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "calib.json"
            npz_path = Path(tmp) / "calib.npz"
            save_calibration(calib, json_path)
            save_calibration(calib, npz_path)

            k_j, d_j, _ = load_calibration(json_path)
            k_n, d_n, _ = load_calibration(npz_path)
            self.assertEqual(k_j.shape, (3, 3))
            self.assertEqual(k_n.shape, (3, 3))
            self.assertEqual(d_j.shape[0], 1)
            self.assertEqual(d_n.shape[0], 1)
            np.testing.assert_allclose(k_j, k_n, rtol=1e-5)

    def test_pose_estimation_and_axes_rendering(self):
        w, h = 640, 480
        k = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        d = np.zeros((1, 5), dtype=np.float64)

        detector, dictionary, params = init_aruco_detector("DICT_4X4_50")
        aruco_dict = get_aruco_dictionary("DICT_4X4_50")
        marker = generate_single_marker(aruco_dict, marker_id=1, side_pixels=200, margin_pixels=30)

        canvas = np.full((h, w, 3), 255, dtype=np.uint8)
        canvas[110:370, 190:450] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

        corners, ids = detect_markers_in_frame(canvas, detector, dictionary, params)
        self.assertIsNotNone(ids)
        self.assertEqual(len(ids), 1)

        poses = estimate_marker_poses(corners, ids, marker_size=0.10, camera_matrix=k, dist_coeffs=d)
        self.assertEqual(len(poses), 1)
        self.assertIsNotNone(poses[0])
        self.assertGreater(poses[0]["distance_m"], 0.1)

        obs = extract_marker_observations(0, 0.0, corners, ids, poses=poses)
        self.assertEqual(set(obs[0].keys()), set(POSE_CSV_COLUMNS))

        annotated = render_annotations(
            canvas, corners, ids, 0, 0.0, 30.0,
            poses=poses, camera_matrix=k, dist_coeffs=d, marker_size=0.10,
        )
        self.assertEqual(annotated.shape, canvas.shape)

    def test_trajectory_plot_with_gaps(self):
        segments = _split_contiguous_segments(np.array([0, 1, 2, 5, 6, 10]))
        self.assertEqual(segments, [(0, 3), (3, 5), (5, 6)])

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "pose.csv"
            png_path = Path(tmp) / "traj.png"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=POSE_CSV_COLUMNS)
                writer.writeheader()
                for fn in [0, 1, 2, 6, 7, 8]:
                    writer.writerow({
                        "frame_number": fn,
                        "timestamp_seconds": fn / 30.0,
                        "marker_id": 1,
                        "corner_1_x": 100, "corner_1_y": 100,
                        "corner_2_x": 200, "corner_2_y": 100,
                        "corner_3_x": 200, "corner_3_y": 200,
                        "corner_4_x": 100, "corner_4_y": 200,
                        "tvec_x": 0.05 * fn, "tvec_y": 0.0, "tvec_z": 1.0,
                        "rvec_x": 0.0, "rvec_y": 0.0, "rvec_z": 0.0,
                        "cam_pos_x": -0.05 * fn, "cam_pos_y": 0.0, "cam_pos_z": -1.0,
                        "distance_m": float(np.hypot(0.05 * fn, 1.0)),
                    })

            out = generate_trajectory_plot(csv_path, png_path, marker_id=1, total_frames=10)
            self.assertTrue(out.exists())
            img = cv2.imread(str(out))
            self.assertIsNotNone(img)


if __name__ == "__main__":
    unittest.main()
