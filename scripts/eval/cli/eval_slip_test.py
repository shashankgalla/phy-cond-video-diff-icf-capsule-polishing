#!/usr/bin/env python3
"""Slip evaluation on the test split.

For each test clip and seed:
  1. Condition on (first frame, rpm_norm, slip_gt_from_metadata).
  2. Generate ``num_frames`` frames.
  3. YOLO + tracker → robust ω_c estimator (with all eight gates).
  4. Apply per-suite calibration ``c_suite``.
  5. Record raw / plausibility / plausibility+gt-near outcomes.

Outputs (per seed)
------------------
    seed_<k>/per_clip.csv           one row per evaluated clip
    seed_<k>/summary.json           summary with raw/plaus/gtnear sections
    seed_<k>/per_track/<clip>.csv   optional, when --save_per_track is set

After all seeds, ``multiseed_summary.json`` is written via
``aggregate.write_multiseed_summary``.

Usage
-----
    python -m scripts.eval.cli.eval_slip_test \\
        --model_dir   checkpoints/synthetic_q4_A1_both \\
        --suite       synthetic \\
        --output_dir  eval/synthetic_q4_A1_both/synthetic/slip_test \\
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

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.eval.suites import get_suite  # noqa: E402
from scripts.eval.generate import (  # noqa: E402
    load_model, generate_video, load_test_dataset, save_mp4,
)
from scripts.eval.tracking import (  # noqa: E402
    detect_and_track, estimate_omega_c, build_detector_and_tracker,
    omega_c_from_sc, r_t_from_sc, invert_s_c, tracks_to_rows,
)
from scripts.eval.metrics import summarize_slip_eval  # noqa: E402
from scripts.eval.aggregate import write_multiseed_summary  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True, type=Path)
    p.add_argument("--checkpoint_subdir", default="final")
    p.add_argument("--suite", required=True, choices=["real", "synthetic"])
    p.add_argument("--metadata_csv", type=Path, default=None,
                   help="Override test metadata (LOSO: fold holdout_XX/test.csv)")
    p.add_argument("--output_dir", required=True, type=Path)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--num_clips", default="all")
    p.add_argument("--num_frames", type=int, default=None)
    p.add_argument("--frame_stride", type=int, default=None,
                   help="Temporal stride when loading GT frames (e.g. 10 for longT models)")
    p.add_argument("--cfg_scale", type=float, default=None)
    p.add_argument("--save_videos", action="store_true")
    p.add_argument("--save_per_track", action="store_true")
    p.add_argument("--save_track_points", action="store_true",
                   help="Persist raw tracker points for post-hoc gate sweeps")
    return p.parse_args()


def _select_indices(test_dataset, num_clips: str) -> list[int]:
    n = len(test_dataset)
    if num_clips == "all":
        return list(range(n))
    k = int(num_clips)
    if k >= n:
        return list(range(n))
    step = n / float(k)
    return [int(round(i * step)) for i in range(k)]


def run_one_seed(args, suite, model, test_dataset, indices, seed: int,
                 seed_dir: Path,
                 *, detector, tracker_factory, c_suite: float) -> dict:
    seed_dir.mkdir(parents=True, exist_ok=True)
    print(f"[slip_test] seed={seed}  clips={len(indices)}  c_suite={c_suite:.4f}")

    num_frames = args.num_frames or suite.num_frames
    cfg_scale = args.cfg_scale if args.cfg_scale is not None else suite.cfg_scale
    theta_rad = suite.theta_rad
    rows = []
    per_track_dir = seed_dir / "per_track"
    if args.save_per_track:
        per_track_dir.mkdir(parents=True, exist_ok=True)
    track_points_dir = seed_dir / "track_points"
    if args.save_track_points:
        track_points_dir.mkdir(parents=True, exist_ok=True)

    for ci, idx in enumerate(indices):
        sample = test_dataset[idx]
        cond_image = sample["cond_image"]
        physics_params = sample["physics_params"]

        rpm_norm = float(physics_params[0].item())
        rpm_val_model = rpm_norm * (
            test_dataset.RPM_MAX - test_dataset.RPM_MIN
        ) + test_dataset.RPM_MIN
        # ``physics_params[1]`` IS the slip_gt the model was conditioned on,
        # written by the dataset directly from the CSV's ``slip`` column.
        slip_gt = float(physics_params[1].item())
        # Kinematics use PHYSICAL rpm. The dataset row also carries
        # ``raw_rpm`` for synthetic; for real, the suite lookup is the
        # source of truth and matches the experimental setpoints.
        try:
            row = test_dataset.samples[idx]
        except (AttributeError, IndexError):
            row = {}
        raw_rpm = row.get("raw_rpm") if isinstance(row, dict) else None
        if raw_rpm not in (None, ""):
            try:
                rpm_phys = float(raw_rpm)
            except (TypeError, ValueError):
                rpm_phys = suite.physical_rpm(rpm_val_model)
        else:
            rpm_phys = suite.physical_rpm(rpm_val_model)
        omega_p = float(rpm_phys) * 2.0 * math.pi / 60.0
        omega_c_gt = omega_c_from_sc(omega_p, slip_gt, theta_rad)
        r_t_gt = r_t_from_sc(slip_gt, theta_rad)

        vid_path = seed_dir / "videos" / f"clip{idx}.mp4"
        gen_frames = generate_video(
            model, cond_image, physics_params,
            num_frames=num_frames, cfg_scale=cfg_scale,
            seed=int(seed) * 1_000_003 + idx,
        )
        save_mp4(gen_frames, vid_path, fps=suite.fps)

        gen_w = int(gen_frames.shape[2])
        tracks = detect_and_track(vid_path, suite,
                                  detector=detector,
                                  tracker_factory=tracker_factory)
        est = estimate_omega_c(tracks, suite, gen_w, omega_c_gt=omega_c_gt)

        omega_c_raw = est.omega_c_abs
        omega_c_cal = omega_c_raw / c_suite if np.isfinite(omega_c_raw) else float("nan")
        r_t_cal = (omega_c_cal / max(omega_p, 1e-9)
                   if np.isfinite(omega_c_cal) else float("nan"))
        slip_cal = (invert_s_c(omega_c_cal, omega_p, theta_rad)
                    if np.isfinite(omega_c_cal) else float("nan"))

        rows.append({
            "clip_idx": int(idx),
            "rpm_model": float(rpm_val_model),
            "rpm_physical": float(rpm_phys),
            "slip_gt": float(slip_gt),
            "scene": int(idx),  # stand-in for axis aggregation; not a sweep
            "rpm": float(rpm_phys),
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
            pt_df.to_csv(per_track_dir / f"clip{idx}.csv", index=False)

        if args.save_track_points:
            raw_df = pd.DataFrame(tracks_to_rows(tracks))
            raw_df.to_csv(track_points_dir / f"clip{idx}.csv", index=False)

        if not args.save_videos:
            try:
                vid_path.unlink()
            except OSError:
                pass

        if (ci + 1) % 10 == 0:
            print(f"[slip_test]   {ci + 1}/{len(indices)} clips")

    df = pd.DataFrame(rows)
    df.to_csv(seed_dir / "per_clip.csv", index=False)
    summary = summarize_slip_eval(df, suite_cfg=suite, is_sweep=False, seed=seed)
    summary["seed"] = int(seed)
    summary["c_suite"] = float(c_suite)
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
    print(f"[slip_test] suite={args.suite}  metadata_csv={suite.metadata_csv}  "
          f"model={args.model_dir}  seeds={seeds}")

    test_dataset = load_test_dataset(suite)
    indices = _select_indices(test_dataset, args.num_clips)
    ckpt_dir = args.model_dir / args.checkpoint_subdir
    if not ckpt_dir.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_dir}")

    model = load_model(ckpt_dir, suite)
    detector, tracker_factory = build_detector_and_tracker(suite)
    cal_path = suite.calibration_path
    if cal_path is None or not Path(cal_path).exists():
        print(f"[slip_test] WARNING: no calibration JSON at {cal_path}; "
              "reporting raw ω_c (c_suite=1.0). Provide "
              "scripts/eval/calibration/<suite>.json for production numbers.")
    c_suite = suite.load_calibration()
    print(f"[slip_test] c_suite = {c_suite:.6f} (loaded from {cal_path})")

    for seed in seeds:
        run_one_seed(args, suite, model, test_dataset, indices, seed,
                     args.output_dir / f"seed_{seed}",
                     detector=detector, tracker_factory=tracker_factory,
                     c_suite=c_suite)

    write_multiseed_summary(args.output_dir)
    print(f"[slip_test] DONE  → {args.output_dir}")


if __name__ == "__main__":
    main()
