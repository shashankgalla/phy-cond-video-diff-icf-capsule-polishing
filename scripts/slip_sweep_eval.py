#!/usr/bin/env python3
"""
slip_sweep_eval.py — Controlled-frame slip/velocity controllability sweep.

For each of N conditioning scenes drawn from the test split, generate one
video per (rpm, S_C) grid cell, run the tracking-based velocity estimator on
the output, and report whether generated dynamics track the Lee-model targets:
``omega_c_gt = omega_p * (1 + S_C sin(theta)) / (1 + sin(theta))`` and
``R_T_gt = omega_c_gt / omega_p``. Inverted S_C is retained as a secondary
diagnostic, with separate metrics for physically plausible ``R_T_est`` cases.

Layout
------
  <output_dir>/
    generated_videos/scene{i:02d}_rpm{R}_sc{S}.mp4
    slip_sweep_per_video.csv            one row per generated clip
    slip_sweep_summary.json             per-cell mean + bootstrap CI +
                                        aggregate R_T R², rank_acc, slip MAE

Usage
-----
  python scripts/slip_sweep_eval.py \
      --checkpoint        checkpoints/<expt>/final \
      --metadata_csv      data/test.csv \
      --tracking_config   slip_analysis/method_b_centroid_tracking/configs/default.yaml \
      --output_dir        eval_results/<expt>/slip_sweep
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import cv2
import imageio
import numpy as np
import pandas as pd
import torch
import yaml

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from eval_videos import load_model_for_eval, generate_for_clip  # noqa: E402
from physics_slip_eval import (  # noqa: E402
    invert_s_c, omega_c_from_sc, r_t_from_sc, _track_video, _estimate_omega_c,
    _mae, _r2, _infer_source_frame_size, _scaled_x_geometry,
    _track_physics_stats,
)


def _bootstrap_ci(values, n_resamples: int = 1000, confidence: float = 0.95,
                  seed: int = 0):
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    if arr.size < 2:
        v = float(arr[0])
        return v, v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    samp = arr[idx].mean(axis=1)
    lo_q = (1.0 - confidence) / 2.0
    return (float(arr.mean()),
            float(np.quantile(samp, lo_q)),
            float(np.quantile(samp, 1.0 - lo_q)))


def _save_video(frames_uint8: np.ndarray, path: Path, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(path), fps=float(fps), codec="libx264",
                                quality=8, macro_block_size=1)
    try:
        for f in frames_uint8:
            writer.append_data(f)
    finally:
        writer.close()


def _parse_floats(csv: str) -> list[float]:
    return [float(x) for x in csv.split(",") if x.strip()]


def _parse_ints(csv: str) -> list[int]:
    return [int(x) for x in csv.split(",") if x.strip()]


def _pairwise_rank_fraction(gt, est) -> float | None:
    gt = np.asarray(gt, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    mask = np.isfinite(gt) & np.isfinite(est)
    gt, est = gt[mask], est[mask]
    if gt.size < 2 or np.ptp(gt) < 1e-12:
        return None

    correct, total = 0, 0
    for i in range(len(gt)):
        for j in range(i + 1, len(gt)):
            if gt[i] == gt[j]:
                continue
            total += 1
            if (gt[i] - gt[j]) * (est[i] - est[j]) > 0:
                correct += 1
    return float(correct / total) if total else None


def _rank_acc_by_group(df: pd.DataFrame, group_cols: list[str],
                       gt_col: str, est_col: str) -> list[float]:
    vals = []
    if df.empty:
        return vals
    for _, sub in df.groupby(group_cols):
        v = _pairwise_rank_fraction(sub[gt_col], sub[est_col])
        if v is not None and np.isfinite(v):
            vals.append(v)
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--pretrained_model", type=str, default=None,
                    help="HF id or local SVD path. Default: models/stable-video-diffusion-img2vid-xt if present, else HF id.")
    ap.add_argument("--metadata_csv", type=Path, required=True)
    ap.add_argument("--tracking_config", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--rpms", type=str, default="10,20,30,40")
    ap.add_argument("--slips", type=str, default="0.92,0.94,0.96,0.98")
    ap.add_argument("--n_scenes", type=int, default=8,
                    help="Number of distinct conditioning scenes (clips) from test split.")
    ap.add_argument("--num_frames", type=int, default=30)
    ap.add_argument("--cfg_scale", type=float, default=3.0)
    ap.add_argument("--crop_width", type=int, default=0)
    ap.add_argument("--crop_height", type=int, default=0)
    ap.add_argument("--output_width", type=int, default=0)
    ap.add_argument("--output_height", type=int, default=0)
    ap.add_argument("--resize_factor", type=float, default=0.25)
    ap.add_argument("--min_track_length", type=int, default=10)
    ap.add_argument("--n_bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rt_valid_min", type=float, default=None,
                    help="Lower R_T_est bound for physically gated metrics. "
                         "Default: full S_C=[0,1] Lee-model range with a small buffer.")
    ap.add_argument("--rt_valid_max", type=float, default=None,
                    help="Upper R_T_est bound for physically gated metrics. "
                         "Default: full S_C=[0,1] Lee-model range with a small buffer.")
    ap.add_argument("--reuse_videos", action="store_true",
                    help="Skip generation and evaluate existing generated_videos.")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vid_dir = args.output_dir / "generated_videos"
    vid_dir.mkdir(exist_ok=True)

    rpm_list = _parse_ints(args.rpms)
    slip_list = _parse_floats(args.slips)

    # ── model ────────────────────────────────────────────────────────────
    device = None
    weight_dtype = torch.float16
    if not args.reuse_videos:
        if args.pretrained_model is None:
            local_model = REPO / "models" / "stable-video-diffusion-img2vid-xt"
            args.pretrained_model = str(local_model) if local_model.is_dir() \
                else "stabilityai/stable-video-diffusion-img2vid-xt"

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[slip_sweep] loading checkpoint: {args.checkpoint}")
        pipeline, physics_mlp = load_model_for_eval(
            str(args.checkpoint), args.pretrained_model, device=str(device), dtype=weight_dtype,
        )
        unet, vae = pipeline.unet, pipeline.vae
        image_encoder = pipeline.image_encoder
        feature_extractor = pipeline.feature_extractor
        conditioning_mode = getattr(pipeline, "conditioning_mode", "cross_attn")
        rpm_film = getattr(pipeline, "rpm_film", None)
        if rpm_film is not None:
            rpm_film = rpm_film.to(device, dtype=torch.float32).eval()
        unet.eval(); physics_mlp.eval()
    else:
        print("[slip_sweep] reusing existing generated_videos; model generation skipped")

    # ── dataset (for conditioning images that mirror training preprocessing) ──
    from dataset import PolishingVideoDataset
    test_dataset = PolishingVideoDataset(
        metadata_csv=str(args.metadata_csv),
        crop_width=args.crop_width, crop_height=args.crop_height,
        output_width=args.output_width, output_height=args.output_height,
        resize_factor=args.resize_factor,
        no_crop=True,
        clips_per_sample=1,
        augment=False,
        num_frames=args.num_frames,
        split="test",
    )
    if len(test_dataset) == 0:
        print("[slip_sweep] test dataset is empty; aborting.")
        sys.exit(1)

    n_scenes = min(args.n_scenes, len(test_dataset))
    step = max(1, len(test_dataset) // n_scenes)
    scene_indices = list(range(0, len(test_dataset), step))[:n_scenes]
    print(f"[slip_sweep] scenes={n_scenes}  rpms={rpm_list}  slips={slip_list}  "
          f"→ {n_scenes * len(rpm_list) * len(slip_list)} videos")

    # ── tracking config (for slip estimation on generated videos) ────────
    with open(args.tracking_config) as f:
        tcfg = yaml.safe_load(f)
    kcfg = tcfg.get("kinematics") or {}
    theta_deg = float(kcfg.get("theta_deg", 45.0))
    if "theta_deg" not in kcfg:
        print("[slip_sweep] warning: tracking config has no "
              "kinematics.theta_deg; using 45.0 degrees")
    theta_rad = math.radians(theta_deg)
    fps = float((tcfg.get("video") or {}).get(
        "fps", (tcfg.get("velocity") or {}).get("fps", 100.0)
    ))
    if args.rt_valid_min is None:
        args.rt_valid_min = max(0.0, r_t_from_sc(0.0, theta_rad) - 0.05)
    if args.rt_valid_max is None:
        args.rt_valid_max = r_t_from_sc(1.0, theta_rad) + 0.20
    conf_thresh = tcfg.get("detection", {}).get("conf_threshold", 0.25)
    source_w, source_h = _infer_source_frame_size(args.metadata_csv)
    singularity_threshold = float(tcfg.get("velocity", {}).get("singularity_threshold", 0.95))

    raw_mp = Path(tcfg["model"]["path"])
    if raw_mp.is_absolute() and raw_mp.exists():
        model_path = raw_mp
    else:
        cfg_dir = args.tracking_config.resolve().parent
        method_b_root = cfg_dir.parent
        for cand in [cfg_dir / raw_mp, method_b_root / raw_mp,
                     method_b_root / "models" / raw_mp.name]:
            if cand.exists():
                model_path = cand
                break
        else:
            raise FileNotFoundError(f"YOLO weights not found: {raw_mp}")
    print(f"[slip_sweep] YOLO weights: {model_path}")

    sys.path.insert(0, str(REPO / "slip_analysis" / "method_b_centroid_tracking" / "src"))
    from detection import YOLODetector  # noqa: E402
    detector = YOLODetector(model_path=str(model_path), device=tcfg["model"]["device"])

    RPM_MIN, RPM_MAX = PolishingVideoDataset.RPM_MIN, PolishingVideoDataset.RPM_MAX
    rows = []

    for si, idx in enumerate(scene_indices):
        sample = test_dataset[idx]
        cond_image = sample["cond_image"]
        surface = sample["surface_type"]
        print(f"\n[slip_sweep] scene {si:02d}  (test idx={idx}, surface={surface})")

        for rpm_val in rpm_list:
            rpm_norm = (rpm_val - RPM_MIN) / float(RPM_MAX - RPM_MIN)
            for sc_val in slip_list:
                vid_name = f"scene{si:02d}_rpm{rpm_val}_sc{int(round(sc_val * 100)):03d}.mp4"
                vid_path = vid_dir / vid_name
                if args.reuse_videos:
                    if not vid_path.exists():
                        raise FileNotFoundError(
                            f"--reuse_videos requested but missing {vid_path}"
                        )
                else:
                    cell_seed = (
                        int(args.seed) * 10_000_003
                        + si * 401
                        + rpm_val * 17
                        + int(round(sc_val * 100))
                    )
                    torch.manual_seed(cell_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(cell_seed)
                    pp = torch.tensor([rpm_norm, sc_val], dtype=torch.float32)
                    with torch.no_grad():
                        gen_np = generate_for_clip(
                            unet, vae, image_encoder, feature_extractor, physics_mlp,
                            cond_image, pp, args.num_frames, args.cfg_scale,
                            device, weight_dtype,
                            conditioning_mode=conditioning_mode, rpm_film=rpm_film,
                        )
                    _save_video(gen_np, vid_path, fps=fps)

                tracks = _track_video(detector, tcfg["tracking"], conf_thresh, vid_path)
                cap = cv2.VideoCapture(str(vid_path))
                W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                geom = _scaled_x_geometry(tcfg, W, source_width=source_w)

                omega_c_est, per_track = _estimate_omega_c(
                    tracks, fps=fps,
                    x_min=geom["x_min"], x_max=geom["x_max"],
                    x_center=geom["x_center"],
                    orbit_radius_px=geom["orbit_radius_px"],
                    min_track_length=args.min_track_length,
                    singularity_threshold=singularity_threshold,
                )
                omega_p = rpm_val * 2.0 * math.pi / 60.0
                r_t_gt = r_t_from_sc(sc_val, theta_rad)
                omega_c_gt = omega_c_from_sc(omega_p, sc_val, theta_rad)
                track_phys = _track_physics_stats(
                    per_track, omega_p, theta_rad,
                    args.rt_valid_min, args.rt_valid_max,
                )
                if omega_c_est is None:
                    slip_est = float("nan")
                    r_t_est = float("nan")
                else:
                    slip_est = invert_s_c(omega_c_est, omega_p, theta_rad)
                    r_t_est = omega_c_est / max(omega_p, 1e-8)

                rows.append({
                    "scene": si, "rpm": rpm_val, "slip_gt": sc_val,
                    "video": vid_name, "surface": surface,
                    "omega_p": omega_p,
                    "omega_c_gt": omega_c_gt,
                    "omega_c_est": omega_c_est if omega_c_est is not None else float("nan"),
                    "omega_c_abs_error": abs(omega_c_est - omega_c_gt)
                                         if omega_c_est is not None else float("nan"),
                    "slip_est": slip_est, "R_T_gt": r_t_gt, "R_T_est": r_t_est,
                    "R_T_abs_error": abs(r_t_est - r_t_gt)
                                     if np.isfinite(r_t_est) else float("nan"),
                    "omega_c_est_phys_tracks": track_phys["omega_c_est_phys_tracks"],
                    "slip_est_phys_tracks": track_phys["slip_est_phys_tracks"],
                    "R_T_est_phys_tracks": track_phys["R_T_est_phys_tracks"],
                    "R_T_phys_valid": track_phys["R_T_phys_valid"],
                    "n_track_candidates": track_phys["n_track_candidates"],
                    "n_phys_valid_tracks": track_phys["n_phys_valid_tracks"],
                    "track_phys_valid_frac": track_phys["track_phys_valid_frac"],
                    "n_tracks": len(tracks),
                    "source_width": source_w,
                    "target_width": W,
                    "target_height": H,
                    "x_center_px": geom["x_center"],
                    "orbit_radius_px": geom["orbit_radius_px"],
                    "scale_x": geom["scale_x"],
                })
                print(f"    rpm={rpm_val} S_C={sc_val:.2f} → "
                      f"omega_c_est={omega_c_est if omega_c_est is not None else float('nan'):.3f} "
                      f"(gt={omega_c_gt:.3f})  R_T_est={r_t_est:.3f}  "
                      f"slip_est={slip_est:.3f}  "
                      f"phys_tracks={track_phys['n_phys_valid_tracks']}/"
                      f"{track_phys['n_track_candidates']}  "
                      f"n_tracks={len(tracks)}")

    df = pd.DataFrame(rows)
    per_video_csv = args.output_dir / "slip_sweep_per_video.csv"
    df.to_csv(per_video_csv, index=False)
    print(f"\n[slip_sweep] wrote {per_video_csv}")

    # ── Per-cell aggregation ─────────────────────────────────────────────
    cells = []
    for rpm_val in rpm_list:
        for sc_val in slip_list:
            sub = df[(df["rpm"] == rpm_val) & (df["slip_gt"] == sc_val)]
            sub_phys = sub[sub["R_T_phys_valid"].astype(bool)]
            s_mean, s_lo, s_hi = _bootstrap_ci(sub["slip_est"], n_resamples=args.n_bootstrap,
                                               seed=args.seed)
            s_phys_mean, s_phys_lo, s_phys_hi = _bootstrap_ci(
                sub_phys["slip_est_phys_tracks"], n_resamples=args.n_bootstrap,
                seed=args.seed,
            )
            rt_mean, rt_lo, rt_hi = _bootstrap_ci(sub["R_T_est"], n_resamples=args.n_bootstrap,
                                                  seed=args.seed + 1)
            rt_phys_mean, rt_phys_lo, rt_phys_hi = _bootstrap_ci(
                sub_phys["R_T_est_phys_tracks"], n_resamples=args.n_bootstrap,
                seed=args.seed + 1,
            )
            wc_mean, wc_lo, wc_hi = _bootstrap_ci(sub["omega_c_est"],
                                                  n_resamples=args.n_bootstrap,
                                                  seed=args.seed + 3)
            wc_phys_mean, wc_phys_lo, wc_phys_hi = _bootstrap_ci(
                sub_phys["omega_c_est_phys_tracks"], n_resamples=args.n_bootstrap,
                seed=args.seed + 3,
            )
            cells.append({
                "rpm": rpm_val, "slip_gt": sc_val,
                "n_valid": int(np.isfinite(sub["slip_est"]).sum()),
                "n_phys_valid": int(sub["R_T_phys_valid"].sum()),
                "n_track_candidates": int(sub["n_track_candidates"].sum()),
                "n_phys_valid_tracks": int(sub["n_phys_valid_tracks"].sum()),
                "track_phys_valid_frac": float(
                    sub["n_phys_valid_tracks"].sum()
                    / max(sub["n_track_candidates"].sum(), 1)
                ),
                "omega_c_gt": omega_c_from_sc(
                    rpm_val * 2.0 * math.pi / 60.0, sc_val, theta_rad,
                ),
                "omega_c_est_mean": wc_mean,
                "omega_c_est_ci_lo": wc_lo,
                "omega_c_est_ci_hi": wc_hi,
                "omega_c_est_phys_mean": wc_phys_mean,
                "omega_c_est_phys_ci_lo": wc_phys_lo,
                "omega_c_est_phys_ci_hi": wc_phys_hi,
                "slip_est_mean": s_mean, "slip_est_ci_lo": s_lo, "slip_est_ci_hi": s_hi,
                "slip_est_phys_mean": s_phys_mean,
                "slip_est_phys_ci_lo": s_phys_lo,
                "slip_est_phys_ci_hi": s_phys_hi,
                "R_T_est_mean": rt_mean, "R_T_est_ci_lo": rt_lo, "R_T_est_ci_hi": rt_hi,
                "R_T_est_phys_mean": rt_phys_mean,
                "R_T_est_phys_ci_lo": rt_phys_lo,
                "R_T_est_phys_ci_hi": rt_phys_hi,
                "R_T_gt": r_t_from_sc(sc_val, theta_rad),
            })
    cells_df = pd.DataFrame(cells)
    cells_csv = args.output_dir / "slip_sweep_per_cell.csv"
    cells_df.to_csv(cells_csv, index=False)
    print(f"[slip_sweep] wrote {cells_csv}")

    phys_mask = (
        df["R_T_phys_valid"].astype(bool)
        & np.isfinite(df["omega_c_est_phys_tracks"])
        & np.isfinite(df["R_T_est_phys_tracks"])
        & np.isfinite(df["slip_est_phys_tracks"])
    )
    df_phys = df.loc[phys_mask]

    # Slip-axis controllability: within fixed (scene, rpm), higher S_C should
    # yield higher R_T. This is the cleanest way to evaluate slip conditioning.
    ratio_rank_accs = _rank_acc_by_group(df, ["scene", "rpm"], "R_T_gt", "R_T_est")
    ratio_rank_phys_accs = _rank_acc_by_group(
        df_phys, ["scene", "rpm"], "R_T_gt", "R_T_est_phys_tracks",
    )
    ratio_rank_mean, ratio_rank_lo, ratio_rank_hi = _bootstrap_ci(
        ratio_rank_accs, n_resamples=args.n_bootstrap, seed=args.seed + 2,
    )
    ratio_rank_phys_mean, ratio_rank_phys_lo, ratio_rank_phys_hi = _bootstrap_ci(
        ratio_rank_phys_accs, n_resamples=args.n_bootstrap, seed=args.seed + 4,
    )

    # Speed-axis controllability: within fixed (scene, S_C), higher rpm should
    # yield higher omega_c.
    speed_rank_accs = _rank_acc_by_group(
        df, ["scene", "slip_gt"], "omega_c_gt", "omega_c_est",
    )
    speed_rank_phys_accs = _rank_acc_by_group(
        df_phys, ["scene", "slip_gt"], "omega_c_gt", "omega_c_est_phys_tracks",
    )
    speed_rank_mean, speed_rank_lo, speed_rank_hi = _bootstrap_ci(
        speed_rank_accs, n_resamples=args.n_bootstrap, seed=args.seed + 5,
    )
    speed_rank_phys_mean, speed_rank_phys_lo, speed_rank_phys_hi = _bootstrap_ci(
        speed_rank_phys_accs, n_resamples=args.n_bootstrap, seed=args.seed + 6,
    )

    slip_axis_slip_rank_accs = _rank_acc_by_group(
        df, ["scene", "rpm"], "slip_gt", "slip_est",
    )
    slip_axis_slip_rank_phys_accs = _rank_acc_by_group(
        df_phys, ["scene", "rpm"], "slip_gt", "slip_est_phys_tracks",
    )
    slip_rank_mean, slip_rank_lo, slip_rank_hi = _bootstrap_ci(
        slip_axis_slip_rank_accs, n_resamples=args.n_bootstrap, seed=args.seed + 7,
    )
    slip_rank_phys_mean, slip_rank_phys_lo, slip_rank_phys_hi = _bootstrap_ci(
        slip_axis_slip_rank_phys_accs, n_resamples=args.n_bootstrap,
        seed=args.seed + 8,
    )

    omega_c_r2 = _r2(df["omega_c_gt"], df["omega_c_est"])
    slip_r2 = _r2(df["slip_gt"], df["slip_est"])
    ratio_r2 = _r2(df["R_T_gt"], df["R_T_est"])
    mae_mask = np.isfinite(df["slip_est"])
    omega_c_mae = _mae(df["omega_c_gt"], df["omega_c_est"])
    ratio_mae = _mae(df["R_T_gt"], df["R_T_est"])
    slip_mae = _mae(df["slip_gt"], df["slip_est"])

    omega_c_r2_phys = _r2(df_phys["omega_c_gt"], df_phys["omega_c_est_phys_tracks"])
    slip_r2_phys = _r2(df_phys["slip_gt"], df_phys["slip_est_phys_tracks"])
    ratio_r2_phys = _r2(df_phys["R_T_gt"], df_phys["R_T_est_phys_tracks"])
    omega_c_mae_phys = _mae(df_phys["omega_c_gt"], df_phys["omega_c_est_phys_tracks"])
    ratio_mae_phys = _mae(df_phys["R_T_gt"], df_phys["R_T_est_phys_tracks"])
    slip_mae_phys = _mae(df_phys["slip_gt"], df_phys["slip_est_phys_tracks"])

    summary = {
        "n_scenes": n_scenes,
        "rpms": rpm_list, "slips": slip_list,
        "n_videos": int(len(df)), "n_valid": int(mae_mask.sum()),
        "rt_valid_min": args.rt_valid_min,
        "rt_valid_max": args.rt_valid_max,
        "n_phys_valid": int(phys_mask.sum()),
        "phys_valid_frac": float(phys_mask.mean()) if len(df) else None,
        "n_track_candidates": int(df["n_track_candidates"].sum()),
        "n_phys_valid_tracks": int(df["n_phys_valid_tracks"].sum()),
        "track_phys_valid_frac": (
            float(df["n_phys_valid_tracks"].sum() / max(df["n_track_candidates"].sum(), 1))
            if len(df) else None
        ),
        "theta_deg": theta_deg, "fps": fps,
        "source_width": source_w, "source_height": source_h,
        "omega_c_r2": omega_c_r2,
        "omega_c_mae": omega_c_mae,
        "omega_c_r2_phys": omega_c_r2_phys,
        "omega_c_mae_phys": omega_c_mae_phys,
        "ratio_r2": ratio_r2,
        "ratio_mae": ratio_mae,
        "ratio_r2_phys": ratio_r2_phys,
        "ratio_mae_phys": ratio_mae_phys,
        "slip_r2": slip_r2,
        "slip_mae": slip_mae,
        "slip_r2_phys": slip_r2_phys,
        "slip_mae_phys": slip_mae_phys,
        "slip_axis_ratio_rank_acc_mean": ratio_rank_mean,
        "slip_axis_ratio_rank_acc_ci_lo": ratio_rank_lo,
        "slip_axis_ratio_rank_acc_ci_hi": ratio_rank_hi,
        "slip_axis_ratio_rank_acc_n": len(ratio_rank_accs),
        "slip_axis_ratio_rank_acc_phys_mean": ratio_rank_phys_mean,
        "slip_axis_ratio_rank_acc_phys_ci_lo": ratio_rank_phys_lo,
        "slip_axis_ratio_rank_acc_phys_ci_hi": ratio_rank_phys_hi,
        "slip_axis_ratio_rank_acc_phys_n": len(ratio_rank_phys_accs),
        "speed_axis_omega_rank_acc_mean": speed_rank_mean,
        "speed_axis_omega_rank_acc_ci_lo": speed_rank_lo,
        "speed_axis_omega_rank_acc_ci_hi": speed_rank_hi,
        "speed_axis_omega_rank_acc_n": len(speed_rank_accs),
        "speed_axis_omega_rank_acc_phys_mean": speed_rank_phys_mean,
        "speed_axis_omega_rank_acc_phys_ci_lo": speed_rank_phys_lo,
        "speed_axis_omega_rank_acc_phys_ci_hi": speed_rank_phys_hi,
        "speed_axis_omega_rank_acc_phys_n": len(speed_rank_phys_accs),
        "slip_axis_slip_rank_acc_mean": slip_rank_mean,
        "slip_axis_slip_rank_acc_ci_lo": slip_rank_lo,
        "slip_axis_slip_rank_acc_ci_hi": slip_rank_hi,
        "slip_axis_slip_rank_acc_n": len(slip_axis_slip_rank_accs),
        "slip_axis_slip_rank_acc_phys_mean": slip_rank_phys_mean,
        "slip_axis_slip_rank_acc_phys_ci_lo": slip_rank_phys_lo,
        "slip_axis_slip_rank_acc_phys_ci_hi": slip_rank_phys_hi,
        "slip_axis_slip_rank_acc_phys_n": len(slip_axis_slip_rank_phys_accs),
        # Backward-compatible aliases: the old rank metric was within-rpm
        # slip ordering, which is equivalent to R_T ordering for fixed theta.
        "rank_acc_mean": ratio_rank_mean,
        "rank_acc_ci_lo": ratio_rank_lo,
        "rank_acc_ci_hi": ratio_rank_hi,
        "rank_acc_n_scenes_rpms": len(ratio_rank_accs),
    }
    summary_path = args.output_dir / "slip_sweep_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[slip_sweep] wrote {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
