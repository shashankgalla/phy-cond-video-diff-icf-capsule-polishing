#!/usr/bin/env python3
"""Re-score existing ControlNet ablation videos with the unified evaluator.

The original ``controlnet_ablation/eval.py`` predates the unified slip
evaluation pipeline. This script takes already-generated MP4s and applies the
same suite calibration, physical RPM mapping, robust gates, and metric summary
used by ``scripts.eval.cli.eval_slip_sweep``.

Example
-------
    python -m scripts.eval.cli.rescore_controlnet \\
        --suite real \\
        --videos_dir controlnet_ablation/results/eval/generated_videos \\
        --output_dir controlnet_ablation/results/eval_unified
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.eval.suites import get_suite  # noqa: E402
from scripts.eval.tracking import (  # noqa: E402
    build_detector_and_tracker,
    detect_and_track,
    estimate_omega_c,
    invert_s_c,
    omega_c_from_sc,
    r_t_from_sc,
    tracks_to_rows,
)
from scripts.eval.metrics import summarize_slip_eval, bootstrap_ci  # noqa: E402


VIDEO_RE = re.compile(
    r"scene(?P<scene>\d+)_rpm(?P<rpm>\d+)_sc(?P<sc>\d+)\.mp4$"
)


def _parse_video(path: Path) -> tuple[int, int, float]:
    m = VIDEO_RE.search(path.name)
    if not m:
        raise ValueError(
            f"Video name does not match sceneXX_rpmYY_scZZZ.mp4: {path.name}"
        )
    scene = int(m.group("scene"))
    rpm_model = int(m.group("rpm"))
    slip = int(m.group("sc")) / 100.0
    return scene, rpm_model, slip


def _video_width(path: Path, fallback: int) -> int:
    cap = cv2.VideoCapture(str(path))
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    finally:
        cap.release()
    return w if w > 0 else int(fallback)


def _load_surface_map(csv_path: Path | None) -> dict[str, str]:
    if csv_path is None or not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    if "video" not in df.columns or "surface" not in df.columns:
        return {}
    return {
        str(r["video"]): str(r["surface"])
        for r in df[["video", "surface"]].to_dict("records")
    }


def _write_per_cell(df: pd.DataFrame, out_path: Path, seed: int) -> None:
    rows = []
    for (rpm, slip), sub in df.groupby(["rpm", "slip_gt"]):
        m, lo, hi = bootstrap_ci(
            sub["omega_c_est_calibrated"], n_resamples=500, seed=seed + 17,
        )
        rows.append({
            "rpm": float(rpm),
            "slip_gt": float(slip),
            "n_clips": int(len(sub)),
            "omega_c_gt": float(sub["omega_c_gt"].iloc[0]),
            "omega_c_est_mean": m,
            "omega_c_est_ci_lo": lo,
            "omega_c_est_ci_hi": hi,
            "n_passed_plausibility": int(sub["passed_plausibility"].astype(bool).sum()),
            "n_passed_gt_near": int(sub["passed_gt_near"].astype(bool).sum()),
        })
    pd.DataFrame(rows).to_csv(out_path, index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", required=True, choices=["real", "synthetic"])
    p.add_argument("--videos_dir", required=True, type=Path)
    p.add_argument("--output_dir", required=True, type=Path)
    p.add_argument("--old_per_video_csv", type=Path, default=None,
                   help="Optional old ControlNet CSV for surface labels")
    p.add_argument("--device", default=None,
                   help="Override YOLO device, e.g. cuda:1 or cpu")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed label used for bootstrap/repro bookkeeping")
    p.add_argument("--limit", type=int, default=None,
                   help="Optional first-N videos for a smoke re-score")
    p.add_argument("--save_per_track", action="store_true")
    p.add_argument("--save_track_points", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    suite = get_suite(args.suite)
    if args.device is not None:
        setattr(suite, "device", args.device)

    videos = sorted(args.videos_dir.glob("*.mp4"))
    if args.limit is not None:
        videos = videos[:args.limit]
    if not videos:
        raise FileNotFoundError(f"No MP4 videos found under {args.videos_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_track_dir = args.output_dir / "per_track"
    track_points_dir = args.output_dir / "track_points"
    if args.save_per_track:
        per_track_dir.mkdir(parents=True, exist_ok=True)
    if args.save_track_points:
        track_points_dir.mkdir(parents=True, exist_ok=True)

    c_suite = suite.load_calibration()
    surface_map = _load_surface_map(args.old_per_video_csv)
    detector, tracker_factory = build_detector_and_tracker(suite)

    print(f"[controlnet:rescore] suite={args.suite} videos={len(videos)} "
          f"c_suite={c_suite:.6f} output={args.output_dir}")

    rows = []
    for i, video_path in enumerate(videos):
        scene, rpm_model, slip_gt = _parse_video(video_path)
        rpm_phys = suite.physical_rpm(rpm_model)
        omega_p = float(rpm_phys) * 2.0 * math.pi / 60.0
        omega_c_gt = omega_c_from_sc(omega_p, slip_gt, suite.theta_rad)
        r_t_gt = r_t_from_sc(slip_gt, suite.theta_rad)
        gen_w = _video_width(video_path, suite.output_width)

        tracks = detect_and_track(
            video_path, suite, detector=detector, tracker_factory=tracker_factory,
        )
        est = estimate_omega_c(tracks, suite, gen_w, omega_c_gt=omega_c_gt)
        omega_raw = est.omega_c_abs
        omega_cal = omega_raw / c_suite if np.isfinite(omega_raw) else float("nan")
        r_t_cal = (
            omega_cal / max(omega_p, 1e-9) if np.isfinite(omega_cal) else float("nan")
        )
        slip_cal = (
            invert_s_c(omega_cal, omega_p, suite.theta_rad)
            if np.isfinite(omega_cal) else float("nan")
        )

        rows.append({
            "scene": int(scene),
            "surface": surface_map.get(video_path.name, ""),
            "rpm_model": int(rpm_model),
            "rpm": float(rpm_phys),
            "slip_gt": float(slip_gt),
            "video": video_path.name,
            "source_video_path": str(video_path.resolve()),
            "generated_width": int(gen_w),
            "omega_p": float(omega_p),
            "omega_c_gt": float(omega_c_gt),
            "omega_c_est_raw": float(omega_raw),
            "omega_c_est_calibrated": float(omega_cal),
            "R_T_gt": float(r_t_gt),
            "R_T_est_calibrated": float(r_t_cal),
            "slip_est_calibrated": float(slip_cal),
            "passed_plausibility": bool(est.passed_plausibility),
            "passed_gt_near": bool(est.passed_gt_near)
                if est.passed_gt_near is not None else False,
            "direction_consistent": bool(est.direction_consistent),
            "n_tracks_kept": int(est.n_tracks_kept),
            "n_tracks_total": int(est.n_tracks_total),
            "sign_majority_frac": float(est.sign_majority_frac),
        })

        if args.save_per_track and est.per_track:
            pd.DataFrame([t.__dict__ for t in est.per_track]).to_csv(
                per_track_dir / video_path.with_suffix(".csv").name,
                index=False,
            )
        if args.save_track_points:
            pd.DataFrame(tracks_to_rows(tracks)).to_csv(
                track_points_dir / video_path.with_suffix(".csv").name,
                index=False,
            )

        if (i + 1) % 10 == 0 or (i + 1) == len(videos):
            print(f"[controlnet:rescore]   {i + 1}/{len(videos)} videos")

    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "per_clip.csv", index=False)
    _write_per_cell(df, args.output_dir / "per_cell.csv", seed=args.seed)

    summary = summarize_slip_eval(df, suite_cfg=suite, is_sweep=True, seed=args.seed)
    summary["method"] = "controlnet_ablation_unified_rescore"
    summary["suite"] = args.suite
    summary["videos_dir"] = str(args.videos_dir.resolve())
    summary["c_suite"] = float(c_suite)
    summary["seed"] = int(args.seed)
    with open(args.output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[controlnet:rescore] wrote {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
