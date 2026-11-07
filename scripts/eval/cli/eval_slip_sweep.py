#!/usr/bin/env python3
"""Controllability sweep evaluation (4 scenes × 4 rpm × 4 slip = 64 cells).

For each (scene, rpm, slip, seed) combination:
  1. Use ``scene`` to draw a deterministic first frame from the test set.
  2. Condition on (first frame, rpm_norm, slip).
  3. Generate ``num_frames`` frames.
  4. YOLO + tracker → robust ω_c estimator.
  5. Apply per-suite calibration ``c_suite``.
  6. Record raw / plausibility / plausibility+gt-near outcomes.

This stage is the headline test of slip- and speed-axis controllability.
The grid is held fixed across model checkpoints so cross-model
comparison is apples-to-apples.

Outputs (per seed)
------------------
    seed_<k>/per_clip.csv           one row per (scene, rpm, slip) cell
    seed_<k>/per_cell.csv           per-cell aggregates
    seed_<k>/summary.json           summary with raw/plaus/gtnear sections
                                    + axes block (rank-acc, Spearman)

Usage
-----
    python -m scripts.eval.cli.eval_slip_sweep \\
        --model_dir   checkpoints/synthetic_q4_A1_both \\
        --suite       synthetic \\
        --output_dir  eval/synthetic_q4_A1_both/synthetic/slip_sweep \\
        --seeds       0,1,2,3,4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.eval.suites import get_suite  # noqa: E402
from scripts.eval.generate import (  # noqa: E402
    load_model, generate_video, load_test_dataset, save_mp4,
    deterministic_scene_indices, cell_seed,
)
from scripts.eval.tracking import (  # noqa: E402
    detect_and_track, estimate_omega_c, build_detector_and_tracker,
    omega_c_from_sc, r_t_from_sc, invert_s_c, tracks_to_rows,
)
from scripts.eval.metrics import summarize_slip_eval, bootstrap_ci  # noqa: E402
from scripts.eval.aggregate import write_multiseed_summary  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True, type=Path)
    p.add_argument("--checkpoint_subdir", default="final")
    p.add_argument("--suite", required=True, choices=["real", "synthetic"])
    p.add_argument("--metadata_csv", type=Path, default=None,
                   help="Override test metadata for scene draws (LOSO fold)")
    p.add_argument("--output_dir", required=True, type=Path)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--num_frames", type=int, default=None)
    p.add_argument("--frame_stride", type=int, default=None,
                   help="Temporal stride when loading GT frames (e.g. 10 for longT models)")
    p.add_argument("--cfg_scale", type=float, default=None)
    p.add_argument("--rpms", default=None,
                   help="Override sweep RPM grid (comma-separated)")
    p.add_argument("--slips", default=None,
                   help="Override sweep slip grid (comma-separated)")
    p.add_argument("--n_scenes", type=int, default=None,
                   help="Override number of scenes")
    p.add_argument("--save_videos", action="store_true",
                   help="Persist generated MP4s after tracking")
    p.add_argument("--save_per_track", action="store_true")
    p.add_argument("--save_track_points", action="store_true",
                   help="Persist raw tracker points for post-hoc gate sweeps")
    p.add_argument("--reuse_videos", action="store_true",
                   help="Skip generation; track existing seed_<k>/videos/*")
    return p.parse_args()


def _parse_floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _parse_ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def run_one_seed(args, suite, model, test_dataset, scene_indices,
                 rpm_grid, slip_grid, seed: int, seed_dir: Path,
                 *, detector, tracker_factory, c_suite: float) -> dict:
    seed_dir.mkdir(parents=True, exist_ok=True)
    vid_dir = seed_dir / "videos"
    vid_dir.mkdir(exist_ok=True)
    print(f"[slip_sweep] seed={seed}  cells="
          f"{len(scene_indices)*len(rpm_grid)*len(slip_grid)}  "
          f"c_suite={c_suite:.4f}")

    num_frames = args.num_frames or suite.num_frames
    cfg_scale = args.cfg_scale if args.cfg_scale is not None else suite.cfg_scale
    theta_rad = suite.theta_rad
    rpm_min = test_dataset.RPM_MIN
    rpm_max = test_dataset.RPM_MAX

    rows = []
    per_track_dir = seed_dir / "per_track"
    if args.save_per_track:
        per_track_dir.mkdir(parents=True, exist_ok=True)
    track_points_dir = seed_dir / "track_points"
    if args.save_track_points:
        track_points_dir.mkdir(parents=True, exist_ok=True)

    for si, scene_idx in enumerate(scene_indices):
        sample = test_dataset[scene_idx]
        cond_image = sample["cond_image"]
        surface = str(sample.get("surface_type", ""))
        for rpm_val in rpm_grid:
            # rpm_val here is MODEL-space (used for conditioning); kinematics
            # are computed on the physical RPM the experiment actually runs at.
            rpm_norm = (rpm_val - rpm_min) / float(rpm_max - rpm_min)
            rpm_phys = suite.physical_rpm(rpm_val)
            for sc_val in slip_grid:
                vid_name = (f"scene{si:02d}_rpm{rpm_val:02d}"
                            f"_sc{int(round(sc_val * 100)):03d}.mp4")
                vid_path = vid_dir / vid_name

                if args.reuse_videos:
                    if not vid_path.exists():
                        raise FileNotFoundError(
                            f"--reuse_videos but missing {vid_path}"
                        )
                    import cv2
                    cap = cv2.VideoCapture(str(vid_path))
                    gen_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    cap.release()
                else:
                    pp = torch.tensor([rpm_norm, sc_val], dtype=torch.float32)
                    seed_for_cell = cell_seed(seed, si, rpm_val, sc_val)
                    gen_frames = generate_video(
                        model, cond_image, pp,
                        num_frames=num_frames, cfg_scale=cfg_scale,
                        seed=seed_for_cell,
                    )
                    save_mp4(gen_frames, vid_path, fps=suite.fps)
                    gen_w = int(gen_frames.shape[2])

                omega_p = float(rpm_phys) * 2.0 * math.pi / 60.0
                omega_c_gt = omega_c_from_sc(omega_p, sc_val, theta_rad)
                r_t_gt = r_t_from_sc(sc_val, theta_rad)

                tracks = detect_and_track(vid_path, suite,
                                          detector=detector,
                                          tracker_factory=tracker_factory)
                est = estimate_omega_c(tracks, suite, gen_w,
                                       omega_c_gt=omega_c_gt)

                omega_c_raw = est.omega_c_abs
                omega_c_cal = (omega_c_raw / c_suite
                               if np.isfinite(omega_c_raw) else float("nan"))
                r_t_cal = (omega_c_cal / max(omega_p, 1e-9)
                           if np.isfinite(omega_c_cal) else float("nan"))
                slip_cal = (invert_s_c(omega_c_cal, omega_p, theta_rad)
                            if np.isfinite(omega_c_cal) else float("nan"))

                rows.append({
                    "scene": int(si),
                    "test_idx": int(scene_idx),
                    "surface": surface,
                    "rpm_model": int(rpm_val),
                    "rpm": int(rpm_phys),
                    "slip_gt": float(sc_val),
                    "video": vid_name,
                    "omega_p": omega_p,
                    "omega_c_gt": float(omega_c_gt),
                    "omega_c_est_raw": float(omega_c_raw),
                    "omega_c_est_calibrated": float(omega_c_cal),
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
                    pt_df = pd.DataFrame([t.__dict__ for t in est.per_track])
                    pt_df.to_csv(per_track_dir / vid_name.replace(".mp4", ".csv"),
                                 index=False)

                if args.save_track_points:
                    raw_df = pd.DataFrame(tracks_to_rows(tracks))
                    raw_df.to_csv(track_points_dir / vid_name.replace(".mp4", ".csv"),
                                  index=False)

                if not args.save_videos and not args.reuse_videos:
                    try:
                        vid_path.unlink()
                    except OSError:
                        pass

                print(f"[slip_sweep]   scene{si:02d} rpm{rpm_val:02d} sc{sc_val:.2f} "
                      f"-> ω_c_est={omega_c_cal:.3f} (gt={omega_c_gt:.3f}) "
                      f"sign={est.sign_majority_frac:.2f} "
                      f"plaus={est.passed_plausibility} "
                      f"gt_near={est.passed_gt_near}")

    df = pd.DataFrame(rows)
    df.to_csv(seed_dir / "per_clip.csv", index=False)

    # Per-cell aggregation (mean omega_c_est per cell + bootstrap CI).
    cell_rows = []
    for (rpm_val, sc_val), sub in df.groupby(["rpm", "slip_gt"]):
        m, lo, hi = bootstrap_ci(
            sub["omega_c_est_calibrated"], n_resamples=500, seed=int(seed) * 7 + 1,
        )
        cell_rows.append({
            "rpm": int(rpm_val), "slip_gt": float(sc_val),
            "n_clips": int(len(sub)),
            "omega_c_gt": float(sub["omega_c_gt"].iloc[0]),
            "omega_c_est_mean": m,
            "omega_c_est_ci_lo": lo,
            "omega_c_est_ci_hi": hi,
            "n_passed_plausibility": int(sub["passed_plausibility"]
                                         .astype(bool).sum()),
            "n_passed_gt_near": int(sub["passed_gt_near"]
                                     .astype(bool).sum()),
        })
    pd.DataFrame(cell_rows).to_csv(seed_dir / "per_cell.csv", index=False)

    summary = summarize_slip_eval(df, suite_cfg=suite, is_sweep=True, seed=seed)
    summary["seed"] = int(seed)
    summary["c_suite"] = float(c_suite)
    summary["grid"] = {
        "n_scenes": int(len(scene_indices)),
        "rpm_grid": list(rpm_grid),
        "slip_grid": list(slip_grid),
    }
    with open(seed_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    args = parse_args()
    suite = get_suite(args.suite)
    if args.metadata_csv is not None:
        suite = replace(suite, metadata_csv=args.metadata_csv.resolve())
    if args.frame_stride is not None:
        suite = replace(suite, frame_stride=args.frame_stride)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    rpm_grid = _parse_ints(args.rpms) if args.rpms else suite.rpm_grid
    slip_grid = _parse_floats(args.slips) if args.slips else suite.slip_grid
    n_scenes = args.n_scenes or suite.n_scenes

    print(f"[slip_sweep] suite={args.suite}  metadata_csv={suite.metadata_csv}  "
          f"model={args.model_dir}  "
          f"seeds={seeds}  scenes={n_scenes}  rpms={rpm_grid}  slips={slip_grid}")

    test_dataset = load_test_dataset(suite)
    scene_indices = deterministic_scene_indices(test_dataset, n_scenes)
    print(f"[slip_sweep] scene_indices={scene_indices}")

    ckpt_dir = args.model_dir / args.checkpoint_subdir
    if not ckpt_dir.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_dir}")

    model = load_model(ckpt_dir, suite) if not args.reuse_videos else None
    detector, tracker_factory = build_detector_and_tracker(suite)
    cal_path = suite.calibration_path
    if cal_path is None or not Path(cal_path).exists():
        print(f"[slip_sweep] WARNING: no calibration JSON at {cal_path}; "
              "reporting raw ω_c (c_suite=1.0). Provide "
              "scripts/eval/calibration/<suite>.json for production numbers.")
    c_suite = suite.load_calibration()
    print(f"[slip_sweep] c_suite = {c_suite:.6f} (loaded from {cal_path})")

    for seed in seeds:
        run_one_seed(args, suite, model, test_dataset, scene_indices,
                     rpm_grid, slip_grid, seed,
                     args.output_dir / f"seed_{seed}",
                     detector=detector, tracker_factory=tracker_factory,
                     c_suite=c_suite)

    write_multiseed_summary(args.output_dir)
    print(f"[slip_sweep] DONE  → {args.output_dir}")


if __name__ == "__main__":
    main()
