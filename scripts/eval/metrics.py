"""Metrics for the unified evaluation pipeline.

Two groups of metrics live here:

  * Perceptual:   PSNR, SSIM, LPIPS, FID, FVD-I3D — thin wrappers around
                  the existing implementations in ``scripts/eval_videos.py``
                  so the new pipeline stays one source of truth.
  * Slip / axis:  ω_c-MAE, ω_c-MAPE, R_T-MAE, ω_c-Spearman, slip-axis
                  R_T-rank-acc, speed-axis ω_c-rank-acc + bootstrap CIs.

Notes on what's intentionally NOT here
--------------------------------------
* ``slip_r2`` and ``slip_axis_slip_rank_acc`` are not reported. They are
  affine reparameterizations of ``ratio_r2`` / ``slip_axis_ratio_rank_acc``
  (since R_T_est is linear in ω_c_est which is linear in slip_est), so
  reporting both inflates apparent corroboration.
* ``slip_mae`` is also dropped from the headline. ``omega_c_mae`` and
  ``R_T_mae`` are the physically meaningful, non-affine-redundant numbers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

# FVD percentile-bootstrap cost scales linearly with this; 1000 × sqrtm/cov per
# clip hurts badly with diffusion still resident unless callers offload — keep a
# sane default and allow override via env for tight CI reproduction.
_FVD_BOOTSTRAP = int(os.environ.get("EVAL_FVD_BOOTSTRAP", "256"))


def _perceptual_metrics_torch_device() -> torch.device:
    """Where to run LPIPS / Inception-FID / R3D-FVD during ``eval_perceptual``.

    Default **CPU** keeps diffusion as the only large CUDA resident (stacking
    metric nets beside fp16 diffusion commonly stalls allocation).

    Set ``EVAL_PERCEPTUAL_METRICS_CUDA=1`` to put those nets back on CUDA when
    VRAM allows (faster metric passes).
    """
    if os.environ.get("EVAL_PERCEPTUAL_METRICS_CUDA", "").strip() == "1":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# Perceptual passthroughs (delegate to existing tested implementations)
# ─────────────────────────────────────────────────────────────────────────────

def compute_perceptual_metrics(gt_videos: np.ndarray, gen_videos: np.ndarray,
                               *, skip_fid: bool = False) -> dict:
    """Compute PSNR/SSIM/LPIPS/FID/FVD-I3D on paired videos.

    Inputs are uint8 [N, T, H, W, 3]. Returns a flat dict with named
    means + per-clip arrays for downstream multiseed aggregation.
    """
    from eval_videos import (
        compute_psnr_ssim,
        compute_lpips,
        compute_fid,
        compute_fvd_i3d,
        clear_perceptual_metric_gpu_cache,
    )

    try:
        out: dict = {}
        mt_dev = _perceptual_metrics_torch_device()
        print(
            "[metrics] LPIPS/FID/FVD torch device="
            f"{mt_dev} (set EVAL_PERCEPTUAL_METRICS_CUDA=1 for GPU metrics)",
            flush=True,
        )
        out.update(compute_psnr_ssim(gt_videos, gen_videos))
        out.update(compute_lpips(gt_videos, gen_videos, device=mt_dev))
        if not skip_fid and gt_videos.shape[0] >= 2:
            out["fid"] = compute_fid(gt_videos, gen_videos, device=mt_dev)
            try:
                fvd_val, fvd_lo, fvd_hi = compute_fvd_i3d(
                    gt_videos,
                    gen_videos,
                    device=mt_dev,
                    return_ci=True,
                    n_resamples=_FVD_BOOTSTRAP,
                )
                out["fvd"] = fvd_val
                out["fvd_ci_lo"] = fvd_lo
                out["fvd_ci_hi"] = fvd_hi
            except Exception as e:
                out["fvd"] = float("nan")
                out["fvd_error"] = str(e)
        return out
    finally:
        clear_perceptual_metric_gpu_cache()


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap CI (also used by aggregation step)
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_ci(values: Sequence[float], *, n_resamples: int = 1000,
                 confidence: float = 0.95, seed: int = 0
                ) -> tuple[float, float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    if arr.size < 2:
        v = float(arr[0])
        return v, v, v
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    samples = arr[idx].mean(axis=1)
    lo_q = (1.0 - confidence) / 2.0
    return (
        float(arr.mean()),
        float(np.quantile(samples, lo_q)),
        float(np.quantile(samples, 1.0 - lo_q)),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Magnitude metrics
# ─────────────────────────────────────────────────────────────────────────────

def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 1:
        return float("nan")
    return float(np.mean(np.abs(a[mask] - b[mask])))


def mape(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 1e-9)
    if mask.sum() < 1:
        return float("nan")
    return float(np.mean(np.abs(a[mask] - b[mask]) / np.abs(a[mask])))


def spearman(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    from scipy.stats import spearmanr
    rho, _ = spearmanr(a[mask], b[mask])
    return float(rho)


# ─────────────────────────────────────────────────────────────────────────────
# Pairwise rank accuracy within groups
# ─────────────────────────────────────────────────────────────────────────────

def pairwise_rank_fraction(gt: Sequence[float], est: Sequence[float]
                          ) -> float | None:
    g = np.asarray(gt, dtype=np.float64)
    e = np.asarray(est, dtype=np.float64)
    mask = np.isfinite(g) & np.isfinite(e)
    g, e = g[mask], e[mask]
    if g.size < 2 or np.ptp(g) < 1e-12:
        return None
    correct = total = 0
    for i in range(g.size):
        for j in range(i + 1, g.size):
            if g[i] == g[j]:
                continue
            total += 1
            if (g[i] - g[j]) * (e[i] - e[j]) > 0:
                correct += 1
    return float(correct / total) if total else None


def rank_acc_by_group(df: pd.DataFrame, group_cols: list[str],
                      gt_col: str, est_col: str) -> list[float]:
    if df.empty:
        return []
    out: list[float] = []
    for _, sub in df.groupby(group_cols):
        if len(sub) < 2:
            continue
        v = pairwise_rank_fraction(sub[gt_col].to_numpy(),
                                    sub[est_col].to_numpy())
        if v is not None:
            out.append(v)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Top-level slip-eval summary used by both slip_test and slip_sweep CLIs
# ─────────────────────────────────────────────────────────────────────────────

def _summarize_subset(df: pd.DataFrame, *, n_bootstrap: int = 1000,
                      seed: int = 0) -> dict:
    """Magnitude + Spearman metrics for one row subset (raw / plausibility /
    plausibility+gt-near).
    """
    if df.empty:
        return {"n": 0}
    s = {"n": int(len(df))}
    s["omega_c_mae"] = mae(df["omega_c_gt"], df["omega_c_est_calibrated"])
    s["omega_c_mape"] = mape(df["omega_c_gt"], df["omega_c_est_calibrated"])
    s["R_T_mae"] = mae(df["R_T_gt"], df["R_T_est_calibrated"])
    s["omega_c_spearman"] = spearman(df["omega_c_gt"],
                                     df["omega_c_est_calibrated"])

    mae_ci = bootstrap_ci(
        np.abs(df["omega_c_gt"].to_numpy() -
               df["omega_c_est_calibrated"].to_numpy()),
        n_resamples=n_bootstrap, seed=seed,
    )
    s["omega_c_mae_ci_mean"] = mae_ci[0]
    s["omega_c_mae_ci_lo"] = mae_ci[1]
    s["omega_c_mae_ci_hi"] = mae_ci[2]
    return s


def summarize_slip_eval(df: pd.DataFrame, *, suite_cfg, is_sweep: bool,
                        n_bootstrap: int = 1000, seed: int = 0) -> dict:
    """Compute the full slip-evaluation summary for one seed.

    The DataFrame must contain at least these columns:
        scene, rpm, slip_gt, omega_c_gt, omega_c_est_raw,
        omega_c_est_calibrated, R_T_gt, R_T_est_calibrated,
        passed_plausibility, passed_gt_near, direction_consistent,
        n_tracks_kept, n_tracks_total

    Returns a nested dict:
        {
          "raw":   {... magnitude metrics on all clips ...},
          "plausibility":  {... clips passing plausibility ...},
          "plausibility_gt_near":  {... + GT-near ...},
          "axes": {
            "slip_axis_R_T_rank_acc_mean": ...,
            "speed_axis_omega_c_rank_acc_mean": ...,
            ...
          },
          "health": { ... attrition, direction stats ... },
        }
    """
    summary: dict = {
        "n_clips_total": int(len(df)),
        "n_clips_with_estimate": int(df["omega_c_est_calibrated"].notna().sum()),
    }

    raw_df = df[df["omega_c_est_calibrated"].notna()].copy()
    plaus_df = raw_df[raw_df["passed_plausibility"].astype(bool)]
    gtnear_df = plaus_df[plaus_df["passed_gt_near"].astype(bool)] \
        if "passed_gt_near" in plaus_df.columns else plaus_df.iloc[0:0]

    summary["raw"] = _summarize_subset(raw_df, n_bootstrap=n_bootstrap, seed=seed)
    summary["plausibility"] = _summarize_subset(
        plaus_df, n_bootstrap=n_bootstrap, seed=seed + 1)
    summary["plausibility_gt_near"] = _summarize_subset(
        gtnear_df, n_bootstrap=n_bootstrap, seed=seed + 2)

    health = {
        "n_clips_passed_plausibility": int(len(plaus_df)),
        "n_clips_passed_gt_near": int(len(gtnear_df)),
        "frac_passed_plausibility": float(len(plaus_df) / max(len(df), 1)),
        "frac_passed_gt_near": float(len(gtnear_df) / max(len(df), 1)),
        "frac_direction_consistent": float(
            df["direction_consistent"].astype(bool).mean()
        ) if "direction_consistent" in df.columns else float("nan"),
        "n_tracks_kept_median": float(df["n_tracks_kept"].median())
            if "n_tracks_kept" in df.columns else float("nan"),
        "n_tracks_total_median": float(df["n_tracks_total"].median())
            if "n_tracks_total" in df.columns else float("nan"),
    }
    summary["health"] = health

    # Axis-controllability metrics — only meaningful for the sweep.
    if is_sweep and len(plaus_df) > 0:
        # Slip axis: within fixed (scene, rpm) groups, does R_T_est rank with
        # R_T_gt? (We deliberately only report the R_T-ranking variant since
        # slip_axis_slip_rank is an affine-redundant duplicate.)
        slip_axis = rank_acc_by_group(
            plaus_df, ["scene", "rpm"], "R_T_gt", "R_T_est_calibrated",
        )
        # Speed axis: within fixed (scene, slip_gt), does omega_c rank with rpm?
        speed_axis = rank_acc_by_group(
            plaus_df, ["scene", "slip_gt"],
            "omega_c_gt", "omega_c_est_calibrated",
        )
        sa = bootstrap_ci(slip_axis, n_resamples=n_bootstrap, seed=seed + 3)
        spa = bootstrap_ci(speed_axis, n_resamples=n_bootstrap, seed=seed + 4)
        summary["axes"] = {
            "slip_axis_R_T_rank_acc_mean": sa[0],
            "slip_axis_R_T_rank_acc_ci_lo": sa[1],
            "slip_axis_R_T_rank_acc_ci_hi": sa[2],
            "slip_axis_R_T_rank_acc_n": len(slip_axis),
            "speed_axis_omega_c_rank_acc_mean": spa[0],
            "speed_axis_omega_c_rank_acc_ci_lo": spa[1],
            "speed_axis_omega_c_rank_acc_ci_hi": spa[2],
            "speed_axis_omega_c_rank_acc_n": len(speed_axis),
            "slip_axis_R_T_spearman": spearman(
                plaus_df["R_T_gt"], plaus_df["R_T_est_calibrated"],
            ),
            "speed_axis_omega_c_spearman": spearman(
                plaus_df["omega_c_gt"], plaus_df["omega_c_est_calibrated"],
            ),
        }

    return summary
