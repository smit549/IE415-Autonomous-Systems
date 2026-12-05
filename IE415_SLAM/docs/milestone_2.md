# Milestone 2 Technical Report
## Monocular Camera Calibration & ArUco 3D Pose Estimation

**Course Project:** IE415 Autonomous Systems / Robotics  
**System Title:** Visual-Inertial SLAM with Fiducial Landmark Anchors  
**Milestone:** 2 (Camera Calibration & 3D Pose Estimation)  

---

## 1. Implemented Features

1. **Printable Checkerboard Generator (`generate_checkerboard.py`):**
   - Generates a high-resolution (300 DPI) printable checkerboard PNG (`calibration/checkerboard_9x6_25mm.png`) with configurable inner corner grid (`9x6` default = `10x7` squares), physical square size (`25.0 mm` default), and print scale instructions.

2. **Monocular Camera Calibration (`calibrate_camera.py`):**
   - Supports either a directory/glob of checkerboard images (`--images`) or a recorded calibration video (`--video`, sampled via `--frame_step`).
   - Detects inner corners with `cv2.findChessboardCorners` and refines them with `cv2.cornerSubPix`.
   - Computes the 3×3 camera intrinsic matrix $K$ and lens distortion vector $D$ via `cv2.calibrateCamera`, reporting RMS reprojection error (px) and saving parameters to JSON or NPZ.

3. **3D Pose Estimation & Axis Rendering (`detect_markers.py`):**
   - Preserves all Milestone 1 behavior when `--calibration` is omitted.
   - When `--calibration` and `--marker_size` (in meters) are provided, estimates 3D pose per detected marker via `cv2.solvePnP` (`SOLVEPNP_IPPE_SQUARE` with `SOLVEPNP_ITERATIVE` fallback).
   - Draws 3D XYZ coordinate axes (`cv2.drawFrameAxes`) and distance (`d=...m`) on detected markers.
   - Exports `tvec_x..z`, `rvec_x..z`, `cam_pos_x..z` ($-R^T \mathbf{t}$), and `distance_m` ($\|\mathbf{t}\|_2$) to CSV.

4. **Camera Trajectory Plot (`plot_trajectory.py`):**
   - Generates a 2-panel PNG (`results/camera_trajectory.png` by default in pose mode) showing the top-down camera trajectory (`cam_pos_x` vs `cam_pos_z` relative to the fixed marker at `(0, 0)`) and camera-to-marker distance over time.
   - Leaves visible gaps whenever pose observations are unavailable across frames.

---

## 2. iPhone 16 Calibration Recording Instructions

To ensure the calibrated intrinsics match your test video (`data/real_test.MOV`, recorded at `1080 x 1920` @ `29.98 FPS`):
1. **Print** `calibration/checkerboard_9x6_25mm.png` at **100% scale ("Actual Size" / Do Not Fit to Page)** on A4/Letter paper, and tape/mount it flat onto a rigid surface (e.g., clipboard, book, or foam board).
2. **Verify square size** with a ruler (measure across 10 squares and divide by 10 to get exact meters if your printer scaled slightly).
3. **Match camera settings** on your iPhone 16:
   - Use the **1x Main camera** (do not switch to 0.5x Ultra Wide or zoom).
   - Set **1080p HD at 30 fps** in Camera settings (matching `real_test.MOV`).
   - **Orientation:** Hold the phone in the **same orientation** (portrait `1080x1920`, matching `real_test.MOV`).
   - **Lock focus/exposure (AE/AF Lock):** Tap and hold on the checkerboard before recording, or keep auto-zoom/Macro switching off.
4. **Record a 20–30 second video** moving smoothly around the checkerboard:
   - Cover center, all four corners, and edges of the frame.
   - Include tilted views (~20°–45° pitch and roll) and 2–3 distances (near, medium, far) while keeping the full board inside the frame.
   - Move slowly to avoid motion blur.
5. **Transfer** the video (e.g. `data/iphone16_calib.MOV`) to `IE415_SLAM/data/`.

---

## 3. Commands

```bash
# 1. (Optional) Re-generate checkerboard with custom dimensions
./venv/bin/python generate_checkerboard.py --cols 9 --rows 6 --square_size_mm 25 --dpi 300

# 2. Run camera calibration on recorded iPhone 16 checkerboard video
./venv/bin/python calibrate_camera.py --video data/iphone16_calib.MOV --cols 9 --rows 6 --square_size 0.012 --frame_step 15 --output calibration/iphone16_calib.json

# 3. Run ArUco 3D pose estimation + trajectory plot on real_test.MOV
./venv/bin/python detect_markers.py --input data/real_test.MOV --calibration calibration/iphone16_calib.json --marker_size 0.093 --csv_output results/real_test_pose.csv --video_output results/real_test_pose_detected.mp4 --plot_output results/real_test_trajectory.png --no-display
```

---

## 4. Verification & Experimental Results

### Automated Unit Tests
- `tests/test_milestone2.py`: **4/4 passed** (checkerboard generation/detection, synthetic calibration round-trip, `solvePnP` + `drawFrameAxes`, and gap-preserving trajectory plotting).

### iPhone 16 Camera Calibration (`data/iphone16_calib.MOV`)
- **Approximate physical inputs:** `9x6` inner corners, `0.012 m` (12 mm) square size.
- **Resolution:** `1080 x 1920` px
- **Usable calibration frames:** `15 / 41` sampled frames
- **RMS reprojection error:** `3.1783 px`
- **Intrinsic parameters:** `fx = 1827.69 px`, `fy = 1829.13 px`, `cx = 510.66 px`, `cy = 949.89 px`
- **Distortion coefficients (`D`):** `[0.425474, -4.580412, 0.003371, -0.006083, 16.878009]`
- **Saved calibration file:** `calibration/iphone16_calib.json`

### Real-World 3D Pose Estimation (`data/real_test.MOV`)
- **Approximate physical marker size:** `0.093 m` (93 mm)
- **Total frames processed:** `625`
- **Successful 3D pose estimates:** `304 / 304` marker observations (100% of detected frames, `48.64%` of total video frames, Marker ID `1`)
- **Estimated camera-to-marker distance (`distance_m`):** `0.1701 m` to `0.2633 m` (mean `0.2040 m`)
- **Generated outputs:**
  - `results/real_test_pose.csv`
  - `results/real_test_pose_detected.mp4`
  - `results/real_test_trajectory.png`

---

## 5. Calibration Limitations & Physical Measurement Notes
1. **Elevated Reprojection Error (`3.1783 px`):** Good monocular calibration typically achieves `< 1.0 px` RMS error. Here, `15/41` frames were usable and higher-order radial distortion terms (`k2 = -4.5804`, `k3 = 16.8780`) are unusually large, indicating overfitting from limited checkerboard coverage near image borders, slight paper curvature, or motion blur.
2. **Approximate Physical Measurements:** Both the checkerboard square size (`0.012 m`) and ArUco marker side length (`0.093 m`) are approximate physical measurements; any millimeter-level error in `square_size` or `marker_size` scales estimated 3D translations (`tvec`, `cam_pos`, `distance_m`) proportionally.
3. **Small Checkerboard Size:** A `12 mm` square size occupies a smaller fraction of the `1080 x 1920` frame, increasing corner localization sensitivity compared to a larger `25 mm` print.


