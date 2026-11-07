#!/usr/bin/env python3
"""
physics_slip_eval.py — Validate conditioned S_C on generated videos.

Pipeline
--------
For each generated video ``clip{idx}_rpm{N}_{surface}.mp4``:
  1. Parse (clip_id, rpm, surface) from the filename.
  2. Look up the conditioned S_C from ``metadata_csv`` (falls back to 0.95
     if the CSV has no ``slip`` column, which matches the current dataset).
  3. Run YOLO + UncertaintyAwareTracker on the frames to recover per-track
     centroid trajectories.
  4. Estimate the circulation angular speed ω_c by mapping horizontal
     centroids through the calibrated circular projection
     ``theta(t)=arccos((x(t)-x_c)/R)`` and fitting a slope in time. The
     source-frame calibration is scaled to the generated video width before
     use, and centroid uncertainty is propagated with the delta method.
  5. Invert Lee et al. (2006):
         S_C_est = (ω_c_est · (1 + sinθ)/ω_p − 1) / sinθ
     with ω_p = rpm · 2π/60.
  6. Aggregate raw metrics plus physically gated metrics. The raw metrics
     keep tracking/calibration failures visible; the ``*_phys`` metrics only
     use clips where ``R_T_est`` is near the Lee-model regime
     (default: 0.8 <= R_T_est <= 1.2).
     ``rank_acc`` is set to ``null`` when every conditioned S_C is equal
     (nothing meaningful to rank) — this is the state today since all
     clips are conditioned on S_C = 0.95.

Outputs
-------
    {output_dir}/slip_analysis_results.csv   — per-clip rows
    {output_dir}/slip_analysis_summary.json  — aggregate metrics
"""

import argparse
import json
import math
import re
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")

# Wire in the tracking package from the vendored slip_analysis subtree.
REPO = Path(__file__).resolve().parents[1]
TRACK_SRC = REPO / "slip_analysis" / "method_b_centroid_tracking" / "src"
if str(TRACK_SRC) not in sys.path:
    sys.path.insert(0, str(TRACK_SRC))

try:
    from detection import YOLODetector
    from tracking import UncertaintyAwareTracker
except Exception as e:
    print(f"[physics_slip_eval] Failed to import tracking modules: {e}")
    sys.exit(1)


CLIP_REGEX = re.compile(r"clip(\d+)_rpm(\d+)_(\w+)\.mp4")
# Slip-sweep / baseline naming: scene00_rpm10_sc030.mp4 — here the
# conditioned S_C is carried in the filename (as the integer slip*100).
SWEEP_REGEX = re.compile(r"scene(\d+)_rpm(\d+)_sc(\d+)\.mp4")


# ─────────────────────────────────────────────────────────────────────────────
# Kinematics helpers (Lee et al. 2006, slip at C only)
# ─────────────────────────────────────────────────────────────────────────────

def invert_s_c(omega_c_est: float, omega_p: float, theta_rad: float) -> float:
    """S_C_est = (ω_c_est · (1 + sinθ)/ω_p − 1) / sinθ. Raw, unclipped."""
    sin_t = math.sin(theta_rad)
    return (omega_c_est * (1.0 + sin_t) / max(omega_p, 1e-8) - 1.0) / sin_t


def r_t_from_sc(sc: float, theta_rad: float) -> float:
    """R_T = ω_c / ω_p = (1 + S_C · sinθ) / (1 + sinθ)."""
    sin_t = math.sin(theta_rad)
    return (1.0 + sc * sin_t) / (1.0 + sin_t)


def omega_c_from_sc(omega_p: float, sc: float, theta_rad: float) -> float:
    """Theoretical shell circulation speed from rpm and S_C."""
    return float(omega_p * r_t_from_sc(sc, theta_rad))


# ─────────────────────────────────────────────────────────────────────────────
# Frame iteration + detection + tracking
# ─────────────────────────────────────────────────────────────────────────────

def _iter_frames(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def _detections_from_yolo(detector, frame, conf_thresh: float):
    """Call YOLODetector and return a list of dicts the tracker understands."""
    results = detector(frame, conf=conf_thresh, verbose=False)
    dets = []
    if not results:
        return dets
    r = results[0]
    if getattr(r, "boxes", None) is None:
        return dets
    boxes = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    for bbox, c in zip(boxes, confs):
        # Isotropic 2×2 covariance proxy based on detection confidence —
        # high-confidence detections get tight spatial uncertainty.
        sigma2 = max(1.0, (1.0 - float(c)) * 25.0) ** 2
        dets.append({
            "bbox": np.asarray(bbox, dtype=np.float64),           # [x1, y1, x2, y2]
            "score": float(c),
            "confidence": float(c),
            "covariance": np.array([[sigma2, 0.0], [0.0, sigma2]], dtype=np.float64),
            "uncertainty_data": {"sigma_px": math.sqrt(sigma2)},
        })
    return dets


def _sigma_x_from_covariance(covariance, fallback: float = 2.0) -> float:
    """Extract centroid-x stddev in pixels from tracker/detector covariance."""
    if covariance is None:
        return float(fallback)
    try:
        cov = np.asarray(covariance, dtype=np.float64)
        if cov.size == 16:
            cov = cov.reshape(4, 4)
        if cov.shape == (4, 4):
            # ByteTracker output is Kalman state [cx, cy, w, h]; older detector
            # covariances were [x1, y1, x2, y2]. The [0,0] term is the best
            # available cx variance for tracker output and a conservative proxy
            # for xyxy output.
            var = cov[0, 0]
        elif cov.shape == (2, 2):
            var = cov[0, 0]
        else:
            var = float(np.nanmean(np.diag(cov)))
        if not np.isfinite(var) or var <= 0:
            return float(fallback)
        return float(np.sqrt(var))
    except Exception:
        return float(fallback)


def _track_video(detector, tracker_cfg: dict, conf_thresh: float, video_path: Path):
    """Run detector + tracker per-frame.

    Returns {track_id: [dict(frame, cx, cy, sigma_x, confidence), ...]}.
    """
    tracker = UncertaintyAwareTracker(
        track_thresh=tracker_cfg["track_thresh"],
        high_thresh=tracker_cfg["high_thresh"],
        match_thresh=tracker_cfg["match_thresh"],
        low_thresh=tracker_cfg["low_thresh"],
        track_buffer=tracker_cfg["track_buffer"],
        association_method=tracker_cfg.get("association_method", "mahalanobis_iou"),
        iou_weight=tracker_cfg.get("iou_weight", 0.9),
        mahal_weight=tracker_cfg.get("mahal_weight", 0.1),
    )

    tracks_by_id: dict[int, list] = {}
    for fi, frame in enumerate(_iter_frames(video_path)):
        detections = _detections_from_yolo(detector, frame, conf_thresh)
        active = tracker.update(detections)
        for tr in active:
            tid = tr["track_id"]
            x1, y1, x2, y2 = tr["bbox"]
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            conf = float(tr.get("confidence", 0.5))
            fallback_sigma = max(1.0, (1.0 - conf) * 25.0)
            sigma_x = _sigma_x_from_covariance(
                tr.get("covariance"), fallback=fallback_sigma,
            )
            tracks_by_id.setdefault(tid, []).append({
                "frame": fi,
                "cx": float(cx),
                "cy": float(cy),
                "sigma_x": float(sigma_x),
                "confidence": conf,
            })
    return tracks_by_id


# ─────────────────────────────────────────────────────────────────────────────
# ω_c estimation
# ─────────────────────────────────────────────────────────────────────────────

def _infer_source_frame_size(metadata_csv: Path) -> tuple[int | None, int | None]:
    """Read one source frame from a metadata CSV to recover original W,H."""
    try:
        meta = pd.read_csv(metadata_csv)
        for _, row in meta.iterrows():
            frame_path = Path(row["source_dir"]) / f"frame_{int(row['start_frame']):06d}.png"
            img = cv2.imread(str(frame_path))
            if img is not None:
                h, w = img.shape[:2]
                return int(w), int(h)
    except Exception:
        pass
    return None, None


def _scaled_x_geometry(cfg: dict, target_width: int,
                       source_width: int | None = None) -> dict:
    """Scale offline source-frame orbit calibration to generated-video width."""
    vcfg = cfg.get("velocity", {})
    src_w = float(source_width or vcfg.get("source_width") or target_width)

    if "x_center" in vcfg and "orbit_radius_px" in vcfg:
        x_center_src = float(vcfg["x_center"])
        radius_src = float(vcfg["orbit_radius_px"])
        x_min_src = x_center_src - radius_src
        x_max_src = x_center_src + radius_src
    else:
        x_min_src = float(vcfg.get("x_min", 0.0))
        x_max_src = float(vcfg.get("x_max", src_w))
        x_center_src = 0.5 * (x_min_src + x_max_src)
        radius_src = 0.5 * (x_max_src - x_min_src)

    scale_x = float(target_width) / max(src_w, 1.0)
    return {
        "source_width": src_w,
        "target_width": float(target_width),
        "scale_x": scale_x,
        "x_min": x_min_src * scale_x,
        "x_max": x_max_src * scale_x,
        "x_center": x_center_src * scale_x,
        "orbit_radius_px": max(radius_src * scale_x, 1e-6),
    }


def _coerce_track_arrays(track_pts):
    frames, xs, sigmas, confs = [], [], [], []
    for p in track_pts:
        if isinstance(p, dict):
            frames.append(p["frame"])
            xs.append(p["cx"])
            sigmas.append(p.get("sigma_x", 2.0))
            confs.append(p.get("confidence", 0.5))
        else:
            frames.append(p[0])
            xs.append(p[1])
            sigmas.append(p[3] if len(p) > 3 else 2.0)
            confs.append(p[4] if len(p) > 4 else 0.5)
    return (
        np.asarray(frames, dtype=np.float64),
        np.asarray(xs, dtype=np.float64),
        np.asarray(sigmas, dtype=np.float64),
        np.asarray(confs, dtype=np.float64),
    )


def _unwrap_projected_angles(theta_raw: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Reflection-unwrap arccos-projected angles using x-motion direction."""
    if theta_raw.size == 0:
        return theta_raw
    out = np.empty_like(theta_raw)
    out[0] = theta_raw[0]
    for i in range(1, theta_raw.size):
        dtheta = ((theta_raw[i] - theta_raw[i - 1] + np.pi) % (2 * np.pi)) - np.pi
        dx = xs[i] - xs[i - 1]
        if abs(dx) > 1e-9:
            step = -np.sign(dx) * abs(dtheta)
        else:
            step = dtheta
        out[i] = out[i - 1] + step
    return out


def _omega_from_track(track_pts, fps: float, x_min: float | None = None,
                      x_max: float | None = None, x_center: float | None = None,
                      orbit_radius_px: float | None = None,
                      singularity_threshold: float = 0.95,
                      rho: float = 0.0, **_unused) -> dict:
    """Estimate shell circulation speed from calibrated circular projection.

    We use the mapping from the supplied theory/image:

        x(t) = x_c + R cos(theta(t)),
        theta(t) = arccos((x(t) - x_c) / R),
        omega_c = d theta / dt.

    The offline source-frame calibration is scaled before this function is
    called. Centroid uncertainty is propagated with the delta-method
    denominator R^2 (1 - ((x - x_c) / R)^2); near projection extrema the
    reported uncertainty grows sharply.
    """
    frames, xs, sigma_x, confs = _coerce_track_arrays(track_pts)

    dt = 1.0 / float(fps)
    t = frames * dt

    if x_center is None or orbit_radius_px is None:
        if x_min is None or x_max is None:
            x_min = float(np.nanmin(xs)) if xs.size else 0.0
            x_max = float(np.nanmax(xs)) if xs.size else 1.0
        x_center = 0.5 * (float(x_min) + float(x_max))
        orbit_radius_px = 0.5 * (float(x_max) - float(x_min))

    if t.size < 3 or np.var(t) < 1e-9 or orbit_radius_px <= 0:
        return {
            "n_points": int(xs.size),
            "x_min_obs": float(xs.min()) if xs.size else float("nan"),
            "x_max_obs": float(xs.max()) if xs.size else float("nan"),
            "x_range_frac": float("nan"),
            "theta_min": float("nan"),
            "theta_max": float("nan"),
            "x_center_px": float(x_center) if x_center is not None else float("nan"),
            "orbit_radius_px": float(orbit_radius_px) if orbit_radius_px is not None else float("nan"),
            "v_x_pixels_per_s": float("nan"),
            "omega_uncertainty": float("nan"),
            "omega_meanabs": float("nan"),
            "omega_linfit": float("nan"),
            "omega_endpoint": float("nan"),
        }

    u_raw = (xs - float(x_center)) / float(orbit_radius_px)
    u = np.clip(u_raw, -1.0, 1.0)
    theta_raw = np.arccos(u)
    theta = _unwrap_projected_angles(theta_raw, xs)

    finite = np.isfinite(theta) & np.isfinite(t)
    inside = np.abs(u_raw) < 0.999
    valid = finite & inside
    if valid.sum() < 3:
        valid = finite
    if valid.sum() < 3:
        omega_c = float("nan")
        omega_endpoint = float("nan")
    else:
        omega_c = float(np.polyfit(t[valid], theta[valid], 1)[0])
        omega_endpoint = float((theta[valid][-1] - theta[valid][0])
                               / max(t[valid][-1] - t[valid][0], 1e-8))

    denom = np.maximum(1.0 - u ** 2, 1e-8)
    sigma_phi = sigma_x / (float(orbit_radius_px) * np.sqrt(denom))
    if sigma_phi.size >= 2:
        var_omega = (
            sigma_phi[1:] ** 2
            + sigma_phi[:-1] ** 2
            + 2.0 * float(rho) * sigma_phi[1:] * sigma_phi[:-1]
        ) / (dt ** 2)
        omega_unc = float(np.nanmedian(np.sqrt(np.maximum(var_omega, 0.0))))
        omega_steps = np.diff(theta) / dt
        omega_meanabs = float(np.nanmean(np.abs(omega_steps)))
    else:
        omega_unc = float("nan")
        omega_meanabs = float("nan")

    return {
        "n_points": int(xs.size),
        "x_min_obs": float(xs.min()),
        "x_max_obs": float(xs.max()),
        "x_range_frac": float((xs.max() - xs.min()) / (2.0 * orbit_radius_px))
                        if orbit_radius_px > 0 else float("nan"),
        "theta_min": float(np.nanmin(theta)),
        "theta_max": float(np.nanmax(theta)),
        "x_center_px": float(x_center),
        "orbit_radius_px": float(orbit_radius_px),
        "u_abs_max": float(np.nanmax(np.abs(u_raw))),
        "near_singularity_frac": float(np.mean(np.abs(u_raw) > singularity_threshold)),
        "mean_confidence": float(np.nanmean(confs)) if confs.size else float("nan"),
        "sigma_x_mean": float(np.nanmean(sigma_x)) if sigma_x.size else float("nan"),
        "v_x_pixels_per_s": float("nan"),
        "omega_uncertainty": omega_unc,
        "omega_meanabs": omega_meanabs,
        "omega_linfit": omega_c,
        "omega_endpoint": omega_endpoint,
    }


def _estimate_omega_c(tracks_by_id: dict, fps: float,
                      x_min: float | None = None, x_max: float | None = None,
                      x_center: float | None = None,
                      orbit_radius_px: float | None = None,
                      min_track_length: int = 10,
                      mm_per_pixel: float = 0.012,
                      R_g_meters: float = 10.0e-3,
                      singularity_threshold: float = 0.95,
                      rho: float = 0.0):
    """Returns (omega_c_median_rad_s, per_track_list). ω_c is the median of
    per-track angular estimates across tracks meeting the length threshold.

    ``mm_per_pixel`` and ``R_g_meters`` are accepted for backward
    compatibility with older callers; the calibrated projection geometry
    controls the angular estimate.
    """
    if not tracks_by_id:
        return None, []

    long_tracks = {tid: pts for tid, pts in tracks_by_id.items()
                   if len(pts) >= min_track_length}
    if not long_tracks:
        return None, []

    if x_center is None or orbit_radius_px is None:
        if x_min is None or x_max is None or (x_max - x_min) <= 0:
            return None, []
        x_center = 0.5 * (x_min + x_max)
        orbit_radius_px = 0.5 * (x_max - x_min)
    if orbit_radius_px <= 0:
        return None, []

    per_track = []
    for tid, pts in long_tracks.items():
        info = _omega_from_track(
            pts, fps,
            x_min=x_min, x_max=x_max,
            x_center=x_center, orbit_radius_px=orbit_radius_px,
            singularity_threshold=singularity_threshold,
            rho=rho,
        )
        info["track_id"] = int(tid)
        per_track.append(info)

    # Aggregate signed slopes, then take abs — avoids per-track half-normal bias.
    signed = [t["omega_linfit"] for t in per_track if np.isfinite(t["omega_linfit"])]
    if not signed:
        return None, per_track
    omega_c = abs(float(np.median(signed)))
    if omega_c < 1e-6:
        return None, per_track
    return omega_c, per_track


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────────────────────────────────────

def _r2(y_true, y_pred) -> float | None:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 2:
        return None
    y_true, y_pred = y_true[mask], y_pred[mask]
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot < 1e-12:
        return None
    return float(1.0 - ss_res / ss_tot)


def _mae(y_true, y_pred) -> float | None:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return None
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def _phys_mask(df: pd.DataFrame, rt_min: float, rt_max: float) -> pd.Series:
    if {
        "n_phys_valid_tracks",
        "omega_c_est_phys_tracks",
        "R_T_est_phys_tracks",
        "slip_est_phys_tracks",
    }.issubset(df.columns):
        return (
            (df["n_phys_valid_tracks"] > 0)
            & np.isfinite(df["omega_c_est_phys_tracks"])
            & np.isfinite(df["R_T_est_phys_tracks"])
            & np.isfinite(df["slip_est_phys_tracks"])
        )
    return (
        np.isfinite(df["R_T_est"])
        & np.isfinite(df["slip_est"])
        & df["R_T_est"].between(rt_min, rt_max)
    )


def _track_physics_stats(per_track: list[dict], omega_p: float, theta_rad: float,
                         rt_min: float, rt_max: float) -> dict:
    """Track-level physical validity and aggregate over valid tracks only."""
    signed_all = []
    signed_phys = []
    n_phys = 0

    for tinfo in per_track:
        signed = tinfo.get("omega_linfit", float("nan"))
        if not np.isfinite(signed):
            continue
        omega_abs = abs(float(signed))
        if omega_abs < 1e-8:
            continue
        signed_all.append(float(signed))
        r_t = omega_abs / max(omega_p, 1e-8)
        is_phys = bool(rt_min <= r_t <= rt_max)
        tinfo["R_T_phys_valid"] = is_phys
        if is_phys:
            n_phys += 1
            signed_phys.append(float(signed))

    n_candidates = len(signed_all)
    frac = float(n_phys / n_candidates) if n_candidates else 0.0

    if signed_phys:
        omega_phys = abs(float(np.median(signed_phys)))
        r_t_phys = omega_phys / max(omega_p, 1e-8)
        slip_phys = invert_s_c(omega_phys, omega_p, theta_rad)
    else:
        omega_phys = float("nan")
        r_t_phys = float("nan")
        slip_phys = float("nan")

    return {
        "n_track_candidates": int(n_candidates),
        "n_phys_valid_tracks": int(n_phys),
        "track_phys_valid_frac": frac,
        "omega_c_est_phys_tracks": omega_phys,
        "R_T_est_phys_tracks": r_t_phys,
        "slip_est_phys_tracks": slip_phys,
        "R_T_phys_valid": bool(n_phys > 0),
    }


def _rank_accuracy(slip_gt, slip_est):
    """Fraction of pairs with preserved strict slip rank (skip ties)."""
    gt = np.asarray(slip_gt, dtype=np.float64)
    est = np.asarray(slip_est, dtype=np.float64)
    mask = np.isfinite(gt) & np.isfinite(est)
    gt, est = gt[mask], est[mask]
    if gt.size < 2:
        return None
    # If every GT is equal (current dataset state), ranking is undefined.
    if np.ptp(gt) < 1e-12:
        warnings.warn(
            "All conditioned S_C values are identical — rank_acc is undefined; "
            "emitting null. Re-run once ablations vary S_C at inference."
        )
        return None

    correct, total = 0, 0
    for i in range(len(gt)):
        for j in range(i + 1, len(gt)):
            if gt[i] == gt[j]:
                continue
            total += 1
            if (gt[i] - gt[j]) * (est[i] - est[j]) > 0:
                correct += 1
    return float(correct / total) if total > 0 else None


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated_dir", type=Path, required=True)
    parser.add_argument("--metadata_csv", type=Path, required=True)
    parser.add_argument("--tracking_config", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--theta_deg", type=float, default=None,
                        help="Override V-groove half-angle (degrees). Default: read from config.")
    parser.add_argument("--fps_override", type=float, default=None,
                        help="Override video FPS. Default: read from config.")
    parser.add_argument("--min_track_length", type=int, default=10,
                        help="Drop any track that survives < this many frames.")
    parser.add_argument("--rt_valid_min", type=float, default=None,
                        help="Lower R_T_est bound for physically gated metrics. "
                             "Default: full S_C=[0,1] Lee-model range with a small buffer.")
    parser.add_argument("--rt_valid_max", type=float, default=None,
                        help="Upper R_T_est bound for physically gated metrics. "
                             "Default: full S_C=[0,1] Lee-model range with a small buffer.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.tracking_config) as f:
        cfg = yaml.safe_load(f)

    kcfg = cfg.get("kinematics") or {}
    if args.theta_deg is not None:
        theta_deg = args.theta_deg
    else:
        theta_deg = float(kcfg.get("theta_deg", 45.0))
        if "theta_deg" not in kcfg:
            print("[physics_slip_eval] warning: tracking config has no "
                  "kinematics.theta_deg; using 45.0 degrees")
    theta_rad = math.radians(theta_deg)
    if args.fps_override is not None:
        fps = args.fps_override
    else:
        fps = float((cfg.get("video") or {}).get(
            "fps", (cfg.get("velocity") or {}).get("fps", 100.0)
        ))
    if args.rt_valid_min is None:
        args.rt_valid_min = max(0.0, r_t_from_sc(0.0, theta_rad) - 0.05)
    if args.rt_valid_max is None:
        args.rt_valid_max = r_t_from_sc(1.0, theta_rad) + 0.20
    conf_thresh = cfg.get("detection", {}).get("conf_threshold", 0.25)
    source_w, source_h = _infer_source_frame_size(args.metadata_csv)
    singularity_threshold = float(cfg.get("velocity", {}).get("singularity_threshold", 0.95))
    print(
        f"[physics_slip_eval] source_frame={source_w}x{source_h}  "
        f"fps={fps}  theta={theta_deg}°"
    )

    # Resolve YOLO weights: config stores a relative name (e.g. "best.pt")
    # that the stock pipeline expects to find via its own cwd. Search the
    # tracking config dir, the method_b root, and method_b/models.
    raw_model_path = Path(cfg["model"]["path"])
    if raw_model_path.is_absolute() and raw_model_path.exists():
        resolved_model_path = raw_model_path
    else:
        cfg_dir = args.tracking_config.resolve().parent
        method_b_root = cfg_dir.parent  # .../method_b_centroid_tracking
        candidates = [
            cfg_dir / raw_model_path,
            method_b_root / raw_model_path,
            method_b_root / "models" / raw_model_path.name,
        ]
        resolved_model_path = next((c for c in candidates if c.exists()), None)
        if resolved_model_path is None:
            tried = "\n    ".join(str(c) for c in candidates)
            raise FileNotFoundError(
                f"Could not locate YOLO weights '{raw_model_path}'. Tried:\n    {tried}"
            )
    print(f"[physics_slip_eval] YOLO weights: {resolved_model_path}")

    detector = YOLODetector(
        model_path=str(resolved_model_path),
        device=cfg["model"]["device"],
    )

    metadata = pd.read_csv(args.metadata_csv)
    has_slip_col = "slip" in metadata.columns

    per_clip_rows = []
    per_track_rows = []
    videos = sorted(args.generated_dir.glob("*.mp4"))
    if not videos:
        print(f"[physics_slip_eval] No .mp4 files in {args.generated_dir}")
        sys.exit(1)

    for video_path in videos:
        sweep_m = SWEEP_REGEX.match(video_path.name)
        if sweep_m:
            # scene{i}_rpm{R}_sc{S}.mp4 — S_C encoded in the filename
            clip_id = int(sweep_m.group(1))
            rpm_val = int(sweep_m.group(2))
            slip_gt = float(sweep_m.group(3)) / 100.0
            surface = "sweep"
        else:
            m = CLIP_REGEX.match(video_path.name)
            if not m:
                print(f"  skip (unparsable name): {video_path.name}")
                continue
            clip_id = int(m.group(1))
            rpm_val = int(m.group(2))
            surface = m.group(3)

            # Look up conditioned S_C from metadata.
            if has_slip_col and clip_id < len(metadata):
                slip_gt = float(metadata.iloc[clip_id]["slip"])
            else:
                slip_gt = 0.95

        omega_p = rpm_val * 2.0 * math.pi / 60.0

        print(f"  • {video_path.name}  rpm={rpm_val}  S_C_gt={slip_gt:.3f}")
        tracks = _track_video(detector, cfg["tracking"], conf_thresh, video_path)
        longest_len = max((len(tr) for tr in tracks.values()), default=0)
        n_long = sum(1 for tr in tracks.values() if len(tr) >= args.min_track_length)

        cap = cv2.VideoCapture(str(video_path))
        W_crop = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H_crop = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        geom = _scaled_x_geometry(cfg, W_crop, source_width=source_w)

        omega_c_est, per_track = _estimate_omega_c(
            tracks, fps=fps,
            x_min=geom["x_min"], x_max=geom["x_max"],
            x_center=geom["x_center"],
            orbit_radius_px=geom["orbit_radius_px"],
            min_track_length=args.min_track_length,
            singularity_threshold=singularity_threshold,
        )

        r_t_gt = r_t_from_sc(slip_gt, theta_rad)
        omega_c_gt = omega_c_from_sc(omega_p, slip_gt, theta_rad)
        track_phys = _track_physics_stats(
            per_track, omega_p, theta_rad, args.rt_valid_min, args.rt_valid_max,
        )

        # Per-track details: slip + ratio for each method.
        for tinfo in per_track:
            omega_track_abs = (
                abs(tinfo["omega_linfit"])
                if np.isfinite(tinfo["omega_linfit"]) else float("nan")
            )
            r_t_track = (
                omega_track_abs / max(omega_p, 1e-8)
                if np.isfinite(omega_track_abs) else float("nan")
            )
            row = {
                "clip_id": clip_id,
                "video": video_path.name,
                "rpm": rpm_val,
                "omega_p": omega_p,
                "omega_c_gt": omega_c_gt,
                "slip_gt": slip_gt,
                "R_T_gt": r_t_gt,
                "track_id": tinfo["track_id"],
                "n_points": tinfo["n_points"],
                "x_min_obs": tinfo["x_min_obs"],
                "x_max_obs": tinfo["x_max_obs"],
                "x_range_frac": tinfo["x_range_frac"],
                "theta_min": tinfo.get("theta_min", float("nan")),
                "theta_max": tinfo.get("theta_max", float("nan")),
                "x_center_px": tinfo.get("x_center_px", geom["x_center"]),
                "orbit_radius_px": tinfo.get("orbit_radius_px", geom["orbit_radius_px"]),
                "source_width": geom["source_width"],
                "target_width": W_crop,
                "target_height": H_crop,
                "scale_x": geom["scale_x"],
                "u_abs_max": tinfo.get("u_abs_max", float("nan")),
                "near_singularity_frac": tinfo.get("near_singularity_frac", float("nan")),
                "sigma_x_mean": tinfo.get("sigma_x_mean", float("nan")),
                "omega_uncertainty": tinfo.get("omega_uncertainty", float("nan")),
                "v_x_pixels_per_s": tinfo.get("v_x_pixels_per_s", float("nan")),
                "omega_linfit_signed": tinfo["omega_linfit"],
                "omega_linfit_abs": omega_track_abs,
                "omega_c_abs_error": abs(omega_track_abs - omega_c_gt)
                                     if np.isfinite(omega_track_abs) else float("nan"),
                "R_T_linfit": r_t_track,
                "R_T_abs_error": abs(r_t_track - r_t_gt)
                                 if np.isfinite(r_t_track) else float("nan"),
                "R_T_phys_valid": bool(tinfo.get("R_T_phys_valid", False)),
                "slip_linfit": invert_s_c(omega_track_abs, omega_p, theta_rad)
                               if np.isfinite(omega_track_abs) else float("nan"),
            }
            per_track_rows.append(row)

        if omega_c_est is None:
            slip_est = float("nan")
            r_t_est = float("nan")
        else:
            slip_est = invert_s_c(omega_c_est, omega_p, theta_rad)
            r_t_est = omega_c_est / max(omega_p, 1e-8)

        per_clip_rows.append({
            "clip_id": clip_id,
            "rpm": rpm_val,
            "surface": surface,
            "omega_p": omega_p,
            "omega_c_gt": omega_c_gt,
            "omega_c_est": omega_c_est if omega_c_est is not None else float("nan"),
            "omega_c_abs_error": abs(omega_c_est - omega_c_gt)
                                 if omega_c_est is not None else float("nan"),
            "slip_gt": slip_gt,
            "slip_est": slip_est,
            "R_T_gt": r_t_gt,
            "R_T_est": r_t_est,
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
            "longest_track_len": longest_len,
            "n_long_tracks": n_long,
        })

    df = pd.DataFrame(per_clip_rows)
    csv_path = args.output_dir / "slip_analysis_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")

    # Per-track detailed report.
    if per_track_rows:
        df_tracks = pd.DataFrame(per_track_rows)
        tracks_csv = args.output_dir / "slip_analysis_per_track.csv"
        df_tracks.to_csv(tracks_csv, index=False)
        print(f"Wrote {tracks_csv}  ({len(df_tracks)} tracks across {df_tracks['clip_id'].nunique()} clips)")

    mae_mask = np.isfinite(df["slip_est"])
    phys_mask = _phys_mask(df, args.rt_valid_min, args.rt_valid_max)
    df_phys = df.loc[phys_mask]

    slip_r2 = _r2(df["slip_gt"], df["slip_est"])
    ratio_r2 = _r2(df["R_T_gt"], df["R_T_est"])
    omega_c_r2 = _r2(df["omega_c_gt"], df["omega_c_est"])
    slip_mae = _mae(df["slip_gt"], df["slip_est"])
    ratio_mae = _mae(df["R_T_gt"], df["R_T_est"])
    omega_c_mae = _mae(df["omega_c_gt"], df["omega_c_est"])
    rank_acc = _rank_accuracy(df["slip_gt"], df["slip_est"])

    slip_r2_phys = _r2(df_phys["slip_gt"], df_phys["slip_est_phys_tracks"])
    ratio_r2_phys = _r2(df_phys["R_T_gt"], df_phys["R_T_est_phys_tracks"])
    omega_c_r2_phys = _r2(df_phys["omega_c_gt"], df_phys["omega_c_est_phys_tracks"])
    slip_mae_phys = _mae(df_phys["slip_gt"], df_phys["slip_est_phys_tracks"])
    ratio_mae_phys = _mae(df_phys["R_T_gt"], df_phys["R_T_est_phys_tracks"])
    omega_c_mae_phys = _mae(df_phys["omega_c_gt"], df_phys["omega_c_est_phys_tracks"])
    rank_acc_phys = _rank_accuracy(df_phys["slip_gt"], df_phys["slip_est_phys_tracks"])

    summary = {
        "n_clips": int(len(df)),
        "n_valid": int(mae_mask.sum()),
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
        "theta_deg": theta_deg,
        "fps": fps,
        "source_width": source_w,
        "source_height": source_h,
        "omega_c_r2": omega_c_r2,
        "omega_c_mae": omega_c_mae,
        "omega_c_r2_phys": omega_c_r2_phys,
        "omega_c_mae_phys": omega_c_mae_phys,
        "slip_r2": slip_r2,
        "slip_mae": slip_mae,
        "slip_r2_phys": slip_r2_phys,
        "slip_mae_phys": slip_mae_phys,
        "ratio_r2": ratio_r2,
        "ratio_mae": ratio_mae,
        "ratio_r2_phys": ratio_r2_phys,
        "ratio_mae_phys": ratio_mae_phys,
        "rank_acc": rank_acc,
        "rank_acc_phys": rank_acc_phys,
    }
    json_path = args.output_dir / "slip_analysis_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {json_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
