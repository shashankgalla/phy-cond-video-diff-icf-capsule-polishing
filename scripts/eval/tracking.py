"""Robust ω_c estimator with explicit attrition reporting.

This is the central fix relative to ``scripts/physics_slip_eval.py``. The
problem on generated videos is not the kinematics inversion — it is the
signal extraction:

  * 30-frame clips at 10 RPM cover only ~18° of the orbit, so the linear
    fit slope σ approaches the signal magnitude.
  * SVD generations have YOLO domain shift; many tracks are short and
    fragmented. ``min_track_length=3`` (the q4 config) lets noise dominate.
  * The diffusion sampler can produce occasional reverse motion. The old
    aggregator ``abs(median(signed))`` hid this but biased magnitude
    downward when signs mixed.
  * The only physical filter was ``R_T ∈ [0.8, 1.2]`` — looser than the
    per-clip noise floor on a 0.30 s clip.

This module rebuilds the per-track → per-clip aggregation with eight
gates and surfaces ``per_track`` / ``per_clip`` provenance so the eval
summary can report (raw / plausibility-only / plausibility+GT-near).

Public API
----------
    detect_and_track(video_path, suite_cfg, generated_width)
        → tracks_by_id : dict[int, list[dict]]

    estimate_omega_c(tracks_by_id, suite_cfg, generated_width,
                      omega_c_gt: Optional[float] = None)
        → ClipEstimate
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
import math
import sys

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
_TRACK_SRC = REPO / "slip_analysis" / "method_b_centroid_tracking" / "src"
if str(_TRACK_SRC) not in sys.path:
    sys.path.insert(0, str(_TRACK_SRC))


# Lazy detector / tracker imports — these depend on torch + ultralytics being
# available; we keep them out of module import so unit tests of pure helpers
# don't pay the cost.
def _lazy_imports():
    from detection import YOLODetector  # type: ignore
    from tracking import UncertaintyAwareTracker  # type: ignore
    return YOLODetector, UncertaintyAwareTracker


def _detections_from_yolo(detector, frame_rgb, conf_threshold: float):
    """Convert ultralytics Results into the tracker's dict format.

    Mirrors ``scripts/physics_slip_eval.py:_detections_from_yolo`` but kept
    self-contained so this module has no implicit dependency on the older
    eval script.
    """
    results = detector(frame_rgb, conf=conf_threshold, verbose=False)
    dets = []
    if not results:
        return dets
    r = results[0]
    if getattr(r, "boxes", None) is None:
        return dets
    boxes = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    for bbox, c in zip(boxes, confs):
        sigma2 = max(1.0, (1.0 - float(c)) * 25.0) ** 2
        dets.append({
            "bbox": np.asarray(bbox, dtype=np.float64),
            "score": float(c),
            "confidence": float(c),
            "covariance": np.array([[sigma2, 0.0], [0.0, sigma2]],
                                   dtype=np.float64),
            "uncertainty_data": {"sigma_px": math.sqrt(sigma2)},
        })
    return dets


def _sigma_x_from_covariance(covariance, fallback: float = 2.0) -> float:
    if covariance is None:
        return float(fallback)
    try:
        cov = np.asarray(covariance, dtype=np.float64)
        if cov.size == 16:
            cov = cov.reshape(4, 4)
        if cov.shape in ((4, 4), (2, 2)):
            var = cov[0, 0]
        else:
            var = float(np.nanmean(np.diag(cov)))
        if not np.isfinite(var) or var <= 0:
            return float(fallback)
        return float(np.sqrt(var))
    except Exception:
        return float(fallback)


# ─────────────────────────────────────────────────────────────────────────────
# Result containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrackEstimate:
    track_id: int
    n_points: int
    theta_range_rad: float
    near_singularity_frac: float
    omega_signed: float
    fit_r2: float
    sigma_x_mean: float
    confidence_mean: float
    kept: bool
    drop_reason: str = ""


@dataclass
class ClipEstimate:
    """Output of ``estimate_omega_c`` — everything the summary needs.

    Fields:
        omega_c_signed     signed angular speed (rad/s), in *raw* units
                           (no calibration applied here)
        omega_c_abs        |omega_c_signed|
        n_tracks_total     total tracks emitted by the tracker
        n_tracks_kept      tracks that passed all per-track gates
        sign_majority_frac fraction of kept tracks whose slope sign matches
                           the majority sign
        direction_consistent  True iff ``sign_majority_frac >= threshold``
        passed_plausibility  True iff omega_c_abs is within the plausibility
                              window for the suite's RPM range (no GT used)
        passed_gt_near        True iff |omega_c − omega_c_gt| ≤ κ·omega_c_gt
                              (only set when omega_c_gt is provided)
        per_track          list of TrackEstimate for inspection / debugging
        notes              free-text accumulation of warnings
    """

    omega_c_signed: float = float("nan")
    omega_c_abs: float = float("nan")
    n_tracks_total: int = 0
    n_tracks_kept: int = 0
    sign_majority_frac: float = float("nan")
    direction_consistent: bool = False
    passed_plausibility: bool = False
    passed_gt_near: Optional[bool] = None
    per_track: list[TrackEstimate] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["per_track"] = [asdict(t) for t in self.per_track]
        return d


# ─────────────────────────────────────────────────────────────────────────────
# Detection + tracking
# ─────────────────────────────────────────────────────────────────────────────

def _iter_frames(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def build_detector_and_tracker(suite_cfg):
    """Construct the YOLO detector and ByteTracker for one suite.

    Building once per evaluation run (rather than per video) avoids the
    cost of reloading YOLO weights for every clip.
    """
    YOLODetector, UncertaintyAwareTracker = _lazy_imports()
    tcfg = suite_cfg.tracking
    device = getattr(suite_cfg, "device", "cuda:0")
    detector = YOLODetector(model_path=str(suite_cfg.yolo_weights), device=device)
    tracker_factory = lambda: UncertaintyAwareTracker(
        track_thresh=tcfg.track_thresh,
        high_thresh=tcfg.high_thresh,
        match_thresh=tcfg.match_thresh,
        low_thresh=tcfg.low_thresh,
        track_buffer=tcfg.track_buffer,
        association_method="mahalanobis_iou",
        iou_weight=0.9, mahal_weight=0.1,
    )
    return detector, tracker_factory


def detect_and_track(video_path: Path, suite_cfg, *,
                     detector=None, tracker_factory=None
                    ) -> dict[int, list[dict]]:
    """Run YOLO + UncertaintyAwareTracker and return tracks grouped by id.

    Returns ``{track_id: [{frame, cx, cy, sigma_x, confidence}, ...]}``.
    A fresh tracker is built per video so state from a prior clip does
    not leak.
    """
    if detector is None or tracker_factory is None:
        detector, tracker_factory = build_detector_and_tracker(suite_cfg)
    tracker = tracker_factory()
    tcfg = suite_cfg.tracking

    tracks: dict[int, list[dict]] = {}
    for frame_idx, frame_rgb in enumerate(_iter_frames(video_path)):
        detections = _detections_from_yolo(
            detector, frame_rgb, tcfg.yolo_conf_threshold,
        )
        active = tracker.update(detections)
        for tr in active:
            tid = int(tr["track_id"])
            x1, y1, x2, y2 = tr["bbox"]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            conf = float(tr.get("confidence", 0.5))
            fallback_sigma = max(1.0, (1.0 - conf) * 25.0)
            sigma_x = _sigma_x_from_covariance(
                tr.get("covariance"), fallback=fallback_sigma,
            )
            tracks.setdefault(tid, []).append({
                "frame": frame_idx,
                "cx": float(cx), "cy": float(cy),
                "sigma_x": float(sigma_x),
                "confidence": conf,
            })
    for tid in tracks:
        tracks[tid].sort(key=lambda p: p["frame"])
    return tracks


def tracks_to_rows(tracks_by_id: dict[int, list[dict]]) -> list[dict]:
    """Flatten raw tracker points for replayable post-hoc gate sweeps."""
    rows: list[dict] = []
    for tid, pts in sorted(tracks_by_id.items()):
        for p in pts:
            rows.append({
                "track_id": int(tid),
                "frame": int(p.get("frame", -1)),
                "cx": float(p.get("cx", float("nan"))),
                "cy": float(p.get("cy", float("nan"))),
                "sigma_x": float(p.get("sigma_x", float("nan"))),
                "confidence": float(p.get("confidence", float("nan"))),
            })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Per-track ω fitting (with quality flags)
# ─────────────────────────────────────────────────────────────────────────────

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


def _fit_track(track_pts: list[dict], fps: float, x_center: float,
               orbit_radius_px: float, singularity_u: float
              ) -> tuple[float, float, float, float, float, float, float]:
    """Returns (omega_signed, fit_r2, theta_range, near_sing_frac,
    sigma_x_mean, conf_mean, n_points)."""
    frames = np.asarray([p["frame"] for p in track_pts], dtype=np.float64)
    xs = np.asarray([p["cx"] for p in track_pts], dtype=np.float64)
    sigma_x = np.asarray([p["sigma_x"] for p in track_pts], dtype=np.float64)
    confs = np.asarray([p["confidence"] for p in track_pts], dtype=np.float64)
    n = xs.size
    if n < 3 or orbit_radius_px <= 0:
        return (float("nan"), float("nan"), 0.0, 1.0,
                float("nan"), float("nan"), float(n))

    t = frames / float(fps)
    u_raw = (xs - x_center) / orbit_radius_px
    u = np.clip(u_raw, -1.0 + 1e-9, 1.0 - 1e-9)
    theta_raw = np.arccos(u)
    theta = _unwrap_projected_angles(theta_raw, xs)

    near_sing_frac = float(np.mean(np.abs(u_raw) > singularity_u))
    inside = np.abs(u_raw) < 0.999
    finite = np.isfinite(theta) & np.isfinite(t)
    valid = finite & inside
    if valid.sum() < 3:
        valid = finite
    if valid.sum() < 3:
        return (float("nan"), float("nan"),
                float(np.nanmax(theta) - np.nanmin(theta)) if np.isfinite(theta).any() else 0.0,
                near_sing_frac,
                float(np.mean(sigma_x)) if sigma_x.size else float("nan"),
                float(np.mean(confs)) if confs.size else float("nan"),
                float(n))

    tt = t[valid]; th = theta[valid]
    slope, intercept = np.polyfit(tt, th, 1)
    th_pred = slope * tt + intercept
    ss_res = float(np.sum((th - th_pred) ** 2))
    ss_tot = float(np.sum((th - np.mean(th)) ** 2))
    fit_r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    fit_r2 = max(min(fit_r2, 1.0), -1.0)

    theta_range = float(th.max() - th.min())
    return (float(slope), float(fit_r2), theta_range,
            near_sing_frac,
            float(np.mean(sigma_x)),
            float(np.mean(confs)),
            float(n))


# ─────────────────────────────────────────────────────────────────────────────
# Clip-level aggregation with all 8 gates
# ─────────────────────────────────────────────────────────────────────────────

def _suite_omega_c_window(suite_cfg) -> tuple[float, float]:
    """Return the plausibility (ω_c_min, ω_c_max) window for this suite.

    Built from the suite's *physical* RPM grid (not the model-space label,
    which would understate the angular speeds by a factor of ~2).

    Lower bound: half of the smallest possible ω_c at min(rpm) and min(slip).
    Upper bound: ``factor`` × largest ω_c at max(rpm) and max(slip).
    """
    phys = suite_cfg.physical_rpm_grid
    rpm_min = float(min(phys))
    rpm_max = float(max(phys))
    slip_min = float(min(suite_cfg.slip_grid))
    slip_max = float(max(suite_cfg.slip_grid))
    sin_t = math.sin(suite_cfg.theta_rad)

    rt_min = (1.0 + slip_min * sin_t) / (1.0 + sin_t)
    rt_max = (1.0 + slip_max * sin_t) / (1.0 + sin_t)
    omega_p_min = rpm_min * 2.0 * math.pi / 60.0
    omega_p_max = rpm_max * 2.0 * math.pi / 60.0

    factor = suite_cfg.tracking.plausibility_omega_c_factor
    return (0.5 * omega_p_min * rt_min, factor * omega_p_max * rt_max)


def estimate_omega_c(
    tracks_by_id: dict[int, list[dict]],
    suite_cfg,
    generated_width: int,
    omega_c_gt: Optional[float] = None,
) -> ClipEstimate:
    """Aggregate per-track ω estimates into a single clip-level ω_c with all
    eight gates applied. ``omega_c_gt`` is required only for the GT-near
    gate; everything else is GT-free."""
    out = ClipEstimate(n_tracks_total=len(tracks_by_id))
    if not tracks_by_id:
        out.notes.append("no_tracks")
        return out

    geom = suite_cfg.orbit.scale_to(generated_width)
    fps = suite_cfg.fps
    tcfg = suite_cfg.tracking

    min_len = max(int(round(tcfg.min_track_length_frac * suite_cfg.num_frames)),
                  tcfg.min_track_length_abs)

    per_track: list[TrackEstimate] = []
    for tid, pts in tracks_by_id.items():
        if len(pts) < min_len:
            per_track.append(TrackEstimate(
                track_id=tid, n_points=len(pts),
                theta_range_rad=0.0, near_singularity_frac=1.0,
                omega_signed=float("nan"), fit_r2=float("nan"),
                sigma_x_mean=float("nan"), confidence_mean=float("nan"),
                kept=False, drop_reason="length"))
            continue

        slope, fit_r2, theta_range, near_sing, sx, cf, n = _fit_track(
            pts, fps,
            x_center=geom["x_center"],
            orbit_radius_px=geom["orbit_radius_px"],
            singularity_u=tcfg.singularity_u_threshold,
        )

        kept = True
        reason = ""
        if not np.isfinite(slope):
            kept, reason = False, "fit_failed"
        elif near_sing > tcfg.max_singularity_frac:
            kept, reason = False, "singularity"
        elif theta_range < tcfg.min_theta_range_rad:
            kept, reason = False, "theta_range"
        elif not np.isfinite(fit_r2) or fit_r2 < tcfg.min_track_fit_r2:
            kept, reason = False, "fit_r2"

        per_track.append(TrackEstimate(
            track_id=tid, n_points=int(n),
            theta_range_rad=float(theta_range),
            near_singularity_frac=float(near_sing),
            omega_signed=float(slope), fit_r2=float(fit_r2),
            sigma_x_mean=float(sx), confidence_mean=float(cf),
            kept=kept, drop_reason=reason))

    out.per_track = per_track
    kept = [t for t in per_track if t.kept]
    out.n_tracks_kept = len(kept)

    if out.n_tracks_kept == 0:
        out.notes.append("all_tracks_dropped")
        return out

    # Cross-track outlier rejection (MAD on slope).
    slopes = np.asarray([t.omega_signed for t in kept], dtype=np.float64)
    med = float(np.median(slopes))
    mad = float(np.median(np.abs(slopes - med)))
    if mad > 1e-12:
        keep_mask = np.abs(slopes - med) <= tcfg.cross_track_mad_factor * 1.4826 * mad
        kept = [t for t, k in zip(kept, keep_mask) if k]
        for t, k in zip(per_track, [True] * len(per_track)):
            if t.kept and not (np.abs(t.omega_signed - med) <=
                               tcfg.cross_track_mad_factor * 1.4826 * mad):
                t.kept = False
                t.drop_reason = "mad_outlier"
        out.n_tracks_kept = len(kept)
        slopes = np.asarray([t.omega_signed for t in kept], dtype=np.float64)
    if out.n_tracks_kept == 0:
        out.notes.append("mad_dropped_all")
        return out

    # Sign-consistency check.
    signs = np.sign(slopes)
    pos = float(np.mean(signs > 0))
    neg = float(np.mean(signs < 0))
    out.sign_majority_frac = float(max(pos, neg))
    out.direction_consistent = out.sign_majority_frac >= tcfg.min_sign_majority_frac
    majority_sign = 1.0 if pos >= neg else -1.0

    # Weighted-median aggregation (weights = n_points × max(fit_r2, 0)).
    weights = np.asarray([
        max(t.n_points, 1) * max(t.fit_r2, 0.0) for t in kept
    ], dtype=np.float64)
    if not np.any(weights > 0):
        weights = np.ones_like(slopes)
    order = np.argsort(np.abs(slopes))
    sorted_abs = np.abs(slopes)[order]
    sorted_w = weights[order]
    cw = np.cumsum(sorted_w)
    half = 0.5 * cw[-1]
    pivot = int(np.searchsorted(cw, half))
    pivot = min(pivot, sorted_abs.size - 1)
    omega_abs = float(sorted_abs[pivot])
    omega_signed = float(majority_sign * omega_abs)

    out.omega_c_abs = omega_abs
    out.omega_c_signed = omega_signed

    # Suite plausibility gate (GT-free).
    lo, hi = _suite_omega_c_window(suite_cfg)
    out.passed_plausibility = bool(lo <= omega_abs <= hi)

    # GT-near gate (only if omega_c_gt provided).
    if omega_c_gt is not None and np.isfinite(omega_c_gt) and omega_c_gt > 1e-9:
        kappa = tcfg.gt_near_kappa
        out.passed_gt_near = bool(abs(omega_abs - omega_c_gt) <= kappa * omega_c_gt)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Kinematics helpers (Lee 2006 — single contact slip S_C)
# ─────────────────────────────────────────────────────────────────────────────

def r_t_from_sc(sc: float, theta_rad: float) -> float:
    sin_t = math.sin(theta_rad)
    return (1.0 + sc * sin_t) / (1.0 + sin_t)


def omega_c_from_sc(omega_p: float, sc: float, theta_rad: float) -> float:
    return float(omega_p * r_t_from_sc(sc, theta_rad))


def invert_s_c(omega_c_est: float, omega_p: float, theta_rad: float) -> float:
    sin_t = math.sin(theta_rad)
    return (omega_c_est * (1.0 + sin_t) / max(omega_p, 1e-8) - 1.0) / sin_t
