"""
==============================================================================
IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors
Milestone 8: Consolidated Multi-Experiment Evaluation
Module: evaluate_experiments.py
==============================================================================

Description:
    Processes available experimental datasets (reusing existing valid outputs
    for iphone16_vio) through M4 -> M5 -> M6 into isolated directories, then
    aggregates quantitative metrics into:
      - results/evaluation_summary.csv
      - results/evaluation_summary.json
      - results/evaluation_comparison.png
==============================================================================
"""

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

EXPERIMENTS = [
    ("iphone16_vio", "data/iphone16_vio.zip", True, "Baseline mixed handheld sequence"),
    ("test_linear", "data/test_linear.zip", False, "Nominal 0.30 m linear movement (unconfirmed GT)"),
    ("test_loop", "data/test_loop.zip", False, "Nominal 0.30 x 0.20 m rectangular loop (unconfirmed GT)"),
    ("test_repeat", "data/test_repeat.zip", False, "Repeatability sequence"),
    ("test_challenging", "data/test_challenging.zip", False, "Challenging motion / marker-loss sequence"),
]


def _ensure_experiment_processed(
    name: str,
    zip_path: Path,
    is_root: bool,
    script_dir: Path,
    calib_path: Path,
    marker_size: float,
) -> Optional[Path]:
    """Process dataset if ZIP exists and outputs are not yet present; return results dir or None."""
    if not zip_path.exists():
        return None

    extract_dir = script_dir / "data" / name
    results_dir = (script_dir / "results") if is_root else (script_dir / "results" / name)

    needed = [
        results_dir / "dataset_summary.json",
        results_dir / "vio_summary.json",
        results_dir / "slam_summary.json",
        results_dir / "slam_trajectory.csv",
        results_dir / "landmark_map.json",
    ]
    if all(p.exists() for p in needed):
        print(f"[REUSE] Existing valid outputs found for '{name}' in {results_dir}")
        return results_dir

    print(f"\n[RUN] Processing '{name}' from {zip_path.name} -> {results_dir} ...")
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


def _plot_multi_experiment_comparison(
    available: List[Tuple[str, Path]], output_path: Path
) -> None:
    """Render a side-by-side X-Z trajectory comparison PNG for all available experiments."""
    n = max(1, len(available))
    panel_w, panel_h = 460, 460
    pad_x, top_y, bottom_y = 60, 100, 70
    total_w = n * panel_w + (n + 1) * pad_x
    total_h = top_y + panel_h + bottom_y
    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(
        canvas,
        "IE415 SLAM M8 - Multi-Experiment Trajectory Comparison (Baseline VIO vs Landmark SLAM)",
        (40, 38),
        font,
        0.68,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Note: test_repeat.zip and test_challenging.zip were not present in data/.",
        (40, 64),
        font,
        0.46,
        (90, 90, 90),
        1,
        cv2.LINE_AA,
    )

    for idx, (name, rdir) in enumerate(available):
        df = pd.read_csv(rdir / "slam_trajectory.csv")
        with open(rdir / "landmark_map.json", "r", encoding="utf-8") as f:
            lm_map = json.load(f)

        bx = df["base_pos_x"].to_numpy(dtype=float)
        bz = df["base_pos_z"].to_numpy(dtype=float)
        sx = df["slam_pos_x"].to_numpy(dtype=float)
        sz = df["slam_pos_z"].to_numpy(dtype=float)
        lm_x = [v["position_w_m"][0] for v in lm_map.values()]
        lm_z = [v["position_w_m"][2] for v in lm_map.values()]

        all_x = np.concatenate([bx, sx, np.array(lm_x, dtype=float)])
        all_z = np.concatenate([bz, sz, np.array(lm_z, dtype=float)])

        def _b(a: np.ndarray) -> Tuple[float, float]:
            mn, mx = float(np.min(a)), float(np.max(a))
            sp = mx - mn
            if sp < 0.35:
                c = 0.5 * (mn + mx)
                return c - 0.175, c + 0.175
            return mn - 0.12 * sp, mx + 0.12 * sp

        xb, zb = _b(all_x), _b(all_z)
        x0 = pad_x + idx * (panel_w + pad_x)
        y0 = top_y
        cv2.rectangle(canvas, (x0, y0), (x0 + panel_w, y0 + panel_h), (250, 250, 250), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + panel_w, y0 + panel_h), (90, 90, 90), 1)
        cv2.putText(canvas, name, (x0 + 8, y0 - 10), font, 0.55, (20, 20, 20), 1, cv2.LINE_AA)

        def _mp(x: float, z: float) -> Tuple[int, int]:
            return (
                int(round(x0 + (x - xb[0]) / (xb[1] - xb[0]) * panel_w)),
                int(round(y0 + panel_h - (z - zb[0]) / (zb[1] - zb[0]) * panel_h)),
            )

        bpts = [_mp(bx[i], bz[i]) for i in range(len(bx))]
        spts = [_mp(sx[i], sz[i]) for i in range(len(sx))]
        for i in range(1, len(bpts)):
            cv2.line(canvas, bpts[i - 1], bpts[i], (170, 170, 170), 2, cv2.LINE_AA)
        for i in range(1, len(spts)):
            cv2.line(canvas, spts[i - 1], spts[i], (210, 90, 20), 2, cv2.LINE_AA)
        for mid_str, lm in lm_map.items():
            lx, lz = _mp(lm["position_w_m"][0], lm["position_w_m"][2])
            cv2.rectangle(canvas, (lx - 6, lz - 6), (lx + 6, lz + 6), (0, 0, 0), 2)
        cv2.circle(canvas, spts[0], 5, (40, 170, 40), -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (spts[-1][0] - 4, spts[-1][1] - 4), (spts[-1][0] + 4, spts[-1][1] + 4), (30, 30, 220), -1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)


def main() -> None:
    """Run consolidated evaluation across all 5 configured datasets."""
    script_dir = Path(__file__).resolve().parent
    calib_path = script_dir / "calibration" / "iphone16_sensor_calib.json"
    results_root = script_dir / "results"
    marker_size = 0.093

    rows: List[Dict[str, Any]] = []
    available_dirs: List[Tuple[str, Path]] = []

    for name, rel_zip, is_root, nominal_ref in EXPERIMENTS:
        rdir = _ensure_experiment_processed(
            name=name,
            zip_path=script_dir / rel_zip,
            is_root=is_root,
            script_dir=script_dir,
            calib_path=calib_path,
            marker_size=marker_size,
        )
        if rdir is None:
            rows.append({
                "experiment": name,
                "status": "MISSING_DATASET",
                "camera_frames": None,
                "camera_fps": None,
                "imu_hz": None,
                "marker_coverage_pct": None,
                "tracking_coverage_pct": None,
                "unique_landmarks": None,
                "relocalizations": None,
                "corrections": None,
                "baseline_path_m": None,
                "slam_path_m": None,
                "baseline_disp_m": None,
                "slam_disp_m": None,
                "mean_reproj_err_px": None,
                "closed_loop_err_m": None,
                "nominal_reference": nominal_ref,
            })
            continue

        available_dirs.append((name, rdir))
        ds = json.load(open(rdir / "dataset_summary.json", encoding="utf-8"))
        vs = json.load(open(rdir / "vio_summary.json", encoding="utf-8"))
        ss = json.load(open(rdir / "slam_summary.json", encoding="utf-8"))
        lm = json.load(open(rdir / "landmark_map.json", encoding="utf-8"))

        errs = [v["mean_reproj_err_px"] for v in lm.values() if v.get("mean_reproj_err_px") is not None]
        mean_reproj = round(float(np.mean(errs)), 3) if errs else None
        slam_disp = ss["slam_corrected_metrics"]["net_displacement_m"]

        rows.append({
            "experiment": name,
            "status": "PROCESSED",
            "camera_frames": ds["camera"]["frame_count"],
            "camera_fps": ds["camera"]["measured_fps"],
            "imu_hz": ds["imu_frequencies_hz"]["accelerometer"],
            "marker_coverage_pct": ss["marker_coverage_pct"],
            "tracking_coverage_pct": vs["tracking_coverage_pct"],
            "unique_landmarks": str(ss["unique_landmarks"]),
            "relocalizations": ss["relocalization_count"],
            "corrections": ss["correction_event_count"],
            "baseline_path_m": ss["baseline_aligned_metrics"]["path_length_m"],
            "slam_path_m": ss["slam_corrected_metrics"]["path_length_m"],
            "baseline_disp_m": ss["baseline_aligned_metrics"]["net_displacement_m"],
            "slam_disp_m": slam_disp,
            "mean_reproj_err_px": mean_reproj,
            "closed_loop_err_m": slam_disp if "loop" in name else None,
            "nominal_reference": nominal_ref,
        })

    eval_df = pd.DataFrame(rows)
    eval_csv = results_root / "evaluation_summary.csv"
    eval_json = results_root / "evaluation_summary.json"
    eval_png = results_root / "evaluation_comparison.png"

    eval_df.to_csv(eval_csv, index=False)
    _plot_multi_experiment_comparison(available_dirs, eval_png)

    summary_payload = {
        "calibration_file": str(calib_path),
        "marker_size_m": marker_size,
        "experiments_processed": [n for n, _ in available_dirs],
        "experiments_missing": [r["experiment"] for r in rows if r["status"] != "PROCESSED"],
        "repeatability_comparison": "Unavailable: test_repeat.zip not present in data/.",
        "results": rows,
    }
    with open(eval_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n" + "=" * 65)
    print("  IE415 SLAM - CONSOLIDATED EVALUATION COMPLETE")
    print("=" * 65)
    print(eval_df[["experiment", "status", "camera_frames", "marker_coverage_pct", "tracking_coverage_pct", "slam_path_m", "slam_disp_m"]].to_string(index=False))
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
