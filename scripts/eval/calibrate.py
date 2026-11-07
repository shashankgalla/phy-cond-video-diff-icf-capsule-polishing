"""Per-suite ω_c calibration.

Goal
----
The tracking pipeline has a small but non-zero geometric bias on real
videos (you measured ~0.02 calibration bias). Once that bias is fixed
on a known-good calibration set, the same scalar correction can be
applied to every generated video evaluated under the same suite —
so the two suites do not silently absorb different drift.

Method
------
We fit a single scalar ``c_suite`` minimizing

    Σ_i (omega_c_est_raw_i / c_suite − omega_c_gt_i)²

across a held-out calibration set. The closed-form OLS-on-ratio
solution is

    c_suite = Σ_i omega_c_est_raw_i² / Σ_i (omega_c_est_raw_i · omega_c_gt_i)

The result is written to ``suite_cfg.calibration_path`` as JSON. It is
*not* applied during fitting (we want raw-vs-gt to be auditable); the
slip-eval drivers load and apply ``c_suite`` themselves.

Calibration sources per suite
-----------------------------
* ``real``       Real polishing videos (e.g. ``dataset/baseline_expts``)
                 with known nominal RPM and an experimentally-true
                 single slip value (~0.95). Used to lock down camera
                 geometry.
* ``synthetic``  Blender-rendered controlled-c-slip videos with known
                 ω_c (= rpm · R_T_target). Used to lock down the q4
                 detector path.

You point ``cli/fit_calibration.py`` at a directory of MP4 (or frame-
sequence) clips with known (rpm, slip) and it computes one scalar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional
import json
import math

import numpy as np
import pandas as pd

from .tracking import (
    detect_and_track, estimate_omega_c, build_detector_and_tracker,
    omega_c_from_sc,
)
from .suites import SuiteConfig


def _omega_p(rpm: float) -> float:
    return float(rpm) * 2.0 * math.pi / 60.0


def fit_c_suite(
    suite_cfg: SuiteConfig,
    calibration_set: Iterable[dict],
    *,
    output_dir: Optional[Path] = None,
) -> dict:
    """Run the tracking pipeline on each calibration clip and fit ``c_suite``.

    ``calibration_set`` is an iterable of dicts with keys:
        ``video_path``: path to MP4 or directory of frames
        ``rpm``:        nominal RPM (model-space or experimental — the
                        same value is used to compute ω_p)
        ``slip``:       known S_C (typically ~0.95 for real, varied for
                        synthetic GT renders)
        ``generated_width``: optional, defaults to suite output_width

    Writes a calibration JSON to ``suite_cfg.calibration_path`` (creating
    parent dirs as needed). Returns the same dict.
    """
    detector, tracker_factory = build_detector_and_tracker(suite_cfg)
    rows = []
    for item in calibration_set:
        vp = Path(item["video_path"])
        gen_w = int(item.get("generated_width", suite_cfg.output_width))
        rpm = float(item["rpm"])
        slip = float(item["slip"])
        omega_p = _omega_p(rpm)
        omega_c_gt = omega_c_from_sc(omega_p, slip, suite_cfg.theta_rad)
        tracks = detect_and_track(vp, suite_cfg, detector=detector,
                                  tracker_factory=tracker_factory)
        est = estimate_omega_c(tracks, suite_cfg, gen_w,
                               omega_c_gt=omega_c_gt)
        rows.append({
            "video": str(vp), "rpm": rpm, "slip": slip,
            "omega_c_gt": omega_c_gt,
            "omega_c_est_raw": est.omega_c_abs,
            "n_tracks_kept": est.n_tracks_kept,
            "passed_plausibility": est.passed_plausibility,
            "direction_consistent": est.direction_consistent,
        })

    df = pd.DataFrame(rows)
    fit_df = df[df["passed_plausibility"].astype(bool)
                & df["omega_c_est_raw"].notna()].copy()

    if fit_df.empty:
        raise RuntimeError(
            "No calibration clip passed the plausibility gate; cannot fit "
            "c_suite. Inspect detector/tracker on the calibration set."
        )

    est = fit_df["omega_c_est_raw"].to_numpy()
    gt = fit_df["omega_c_gt"].to_numpy()
    c_suite = float(np.sum(est * est) / max(np.sum(est * gt), 1e-9))

    result = {
        "suite": suite_cfg.name,
        "c_suite": c_suite,
        "n_clips_total": int(len(df)),
        "n_clips_used": int(len(fit_df)),
        "residual_mae_before": float(np.mean(np.abs(est - gt))),
        "residual_mae_after": float(np.mean(np.abs(est / c_suite - gt))),
    }
    cal_path = output_dir or suite_cfg.calibration_path
    if cal_path is not None:
        cal_path = Path(cal_path)
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cal_path, "w") as f:
            json.dump(result, f, indent=2)
        # Also dump per-clip table next to the json for inspection.
        df.to_csv(cal_path.with_suffix(".csv"), index=False)
    return result
