#!/usr/bin/env python3
"""Post-hoc E1 sensitivity analysis for slip evaluation outputs.

This script is deliberately evaluation-only: it never generates videos and
never loads the diffusion model. It has two paths:

* ``c_suite`` sweep: reuses ``seed_*/per_clip.csv`` and rescales
  ``omega_c_est_raw`` by ``c_suite * multiplier``.
* gate sweep: replays the robust estimator from raw tracker points saved by
  ``eval_slip_{test,sweep}.py --save_track_points``.

Example
-------
    python -m scripts.eval.cli.e1_sensitivity \\
        --suite real \\
        --stage_dir eval/A1_both_100_strat_s42_gpu0/real/slip_sweep \\
        --output_dir eval/A1_both_100_strat_s42_gpu0/real/e1_sensitivity
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.eval.suites import get_suite  # noqa: E402
from scripts.eval.tracking import estimate_omega_c, r_t_from_sc, invert_s_c  # noqa: E402
from scripts.eval.metrics import summarize_slip_eval  # noqa: E402


KEY_METRICS = [
    "n_clips_total",
    "n_clips_with_estimate",
    "health.frac_passed_plausibility",
    "health.frac_passed_gt_near",
    "plausibility.n",
    "plausibility.omega_c_mae",
    "plausibility.R_T_mae",
    "axes.speed_axis_omega_c_rank_acc_mean",
    "axes.slip_axis_R_T_rank_acc_mean",
    "axes.speed_axis_omega_c_spearman",
    "axes.slip_axis_R_T_spearman",
]


def _parse_floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _parse_ints(s: str) -> list[int]:
    return [int(float(x)) for x in s.split(",") if x.strip()]


def _flatten_numeric(d: dict, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_numeric(v, key))
        elif isinstance(v, (int, float, np.integer, np.floating)):
            fv = float(v)
            if np.isfinite(fv):
                out[key] = fv
    return out


def _seed_dirs(stage_dir: Path) -> list[Path]:
    dirs = sorted(
        p for p in stage_dir.glob("seed_*")
        if p.is_dir() and (p / "per_clip.csv").exists()
    )
    if not dirs:
        raise FileNotFoundError(f"No seed_*/per_clip.csv under {stage_dir}")
    return dirs


def _seed_from_dir(seed_dir: Path) -> int:
    try:
        return int(seed_dir.name.split("_", 1)[1])
    except Exception:
        return -1


def _stage_is_sweep(stage_dir: Path, stage_kind: str) -> bool:
    if stage_kind == "slip_sweep":
        return True
    if stage_kind == "slip_test":
        return False
    return stage_dir.name == "slip_sweep"


def _summary_c_suite(seed_dir: Path, fallback: float) -> float:
    p = seed_dir / "summary.json"
    if p.exists():
        with open(p) as f:
            d = json.load(f)
        if "c_suite" in d:
            return float(d["c_suite"])

    df = pd.read_csv(seed_dir / "per_clip.csv")
    raw = pd.to_numeric(df.get("omega_c_est_raw"), errors="coerce")
    cal = pd.to_numeric(df.get("omega_c_est_calibrated"), errors="coerce")
    mask = raw.notna() & cal.notna() & (np.abs(cal) > 1e-12)
    if mask.any():
        return float(np.nanmedian(raw[mask].to_numpy() / cal[mask].to_numpy()))
    return float(fallback)


def _recalibrate_df(df: pd.DataFrame, c_suite: float, theta_rad: float) -> pd.DataFrame:
    out = df.copy()
    raw = pd.to_numeric(out["omega_c_est_raw"], errors="coerce").to_numpy()
    omega_p = pd.to_numeric(out["omega_p"], errors="coerce").to_numpy()
    omega_cal = raw / max(float(c_suite), 1e-12)
    out["omega_c_est_calibrated"] = omega_cal
    out["R_T_est_calibrated"] = omega_cal / np.maximum(omega_p, 1e-9)
    out["slip_est_calibrated"] = [
        invert_s_c(float(wc), float(wp), theta_rad)
        if np.isfinite(wc) and np.isfinite(wp) else float("nan")
        for wc, wp in zip(omega_cal, omega_p)
    ]
    return out


def _record(sweep: str, value: float, seed: int, summary: dict,
            *, c_suite_effective: float | None = None) -> dict:
    flat = _flatten_numeric(summary)
    rec = {"sweep": sweep, "value": float(value), "seed": int(seed)}
    if c_suite_effective is not None:
        rec["c_suite_effective"] = float(c_suite_effective)
    rec.update(flat)
    return rec


def _write_tables(rows: list[dict], out_prefix: Path) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(out_prefix.with_name(out_prefix.name + "_per_seed.csv"), index=False)

    long_rows = []
    for (sweep, value), sub in df.groupby(["sweep", "value"], dropna=False):
        for metric in sorted(c for c in df.columns if c not in {"sweep", "value", "seed"}):
            vals = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy()
            if vals.size == 0:
                continue
            long_rows.append({
                "sweep": sweep,
                "value": value,
                "metric": metric,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
                "n": int(vals.size),
                "values": json.dumps([float(v) for v in vals]),
            })
    long = pd.DataFrame(long_rows)
    long.to_csv(out_prefix.with_name(out_prefix.name + "_summary_long.csv"), index=False)

    key_rows = []
    for r in long_rows:
        if r["metric"] in KEY_METRICS or r["metric"] == "c_suite_effective":
            key_rows.append({k: v for k, v in r.items() if k != "values"})
    pd.DataFrame(key_rows).to_csv(
        out_prefix.with_name(out_prefix.name + "_summary_key.csv"),
        index=False,
    )


def run_c_suite_sweep(args, suite, seed_dirs: Iterable[Path], is_sweep: bool) -> list[dict]:
    rows: list[dict] = []
    for seed_dir in seed_dirs:
        seed = _seed_from_dir(seed_dir)
        base_c = _summary_c_suite(seed_dir, suite.load_calibration())
        df = pd.read_csv(seed_dir / "per_clip.csv")
        for mult in args.c_suite_multipliers:
            c_eff = base_c * mult
            df_cal = _recalibrate_df(df, c_eff, suite.theta_rad)
            summary = summarize_slip_eval(
                df_cal, suite_cfg=suite, is_sweep=is_sweep, seed=seed,
            )
            summary["seed"] = int(seed)
            summary["c_suite"] = float(c_eff)
            rows.append(_record(
                "c_suite_multiplier", mult, seed, summary,
                c_suite_effective=c_eff,
            ))
    return rows


def _track_file_for_row(row: pd.Series, track_points_dir: Path) -> Path:
    if "video" in row and isinstance(row["video"], str) and row["video"]:
        return track_points_dir / Path(row["video"]).with_suffix(".csv").name
    if "clip_idx" in row:
        return track_points_dir / f"clip{int(row['clip_idx'])}.csv"
    raise KeyError("Need either a video or clip_idx column to find track points")


def _load_tracks(path: Path) -> dict[int, list[dict]]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return {}
    if df.empty or "track_id" not in df.columns:
        return {}
    tracks: dict[int, list[dict]] = {}
    for r in df.to_dict("records"):
        tid = int(r["track_id"])
        tracks.setdefault(tid, []).append({
            "frame": int(r["frame"]),
            "cx": float(r["cx"]),
            "cy": float(r.get("cy", float("nan"))),
            "sigma_x": float(r.get("sigma_x", 2.0)),
            "confidence": float(r.get("confidence", 0.5)),
        })
    for tid in tracks:
        tracks[tid].sort(key=lambda p: p["frame"])
    return tracks


def _variant_suite(suite, sweep: str, value: float):
    tcfg = suite.tracking
    if sweep == "min_track_length":
        tracking = replace(
            tcfg,
            min_track_length_frac=0.0,
            min_track_length_abs=int(round(value)),
        )
    elif sweep == "min_track_fit_r2":
        tracking = replace(tcfg, min_track_fit_r2=float(value))
    elif sweep == "plausibility_omega_c_factor":
        tracking = replace(tcfg, plausibility_omega_c_factor=float(value))
    else:
        raise ValueError(f"unknown gate sweep: {sweep}")
    return replace(suite, tracking=tracking)


def _row_physical_rpm(row: pd.Series, suite) -> float:
    if "rpm" in row and np.isfinite(float(row["rpm"])):
        return float(row["rpm"])
    if "rpm_physical" in row and np.isfinite(float(row["rpm_physical"])):
        return float(row["rpm_physical"])
    if "rpm_model" in row:
        return float(suite.physical_rpm(row["rpm_model"]))
    raise KeyError("Need rpm, rpm_physical, or rpm_model in per_clip.csv")


def _replay_gate_seed(seed_dir: Path, suite, sweep: str, value: float,
                      c_suite: float, is_sweep: bool) -> dict:
    seed = _seed_from_dir(seed_dir)
    tdir = seed_dir / "track_points"
    if not tdir.exists():
        raise FileNotFoundError(
            f"Missing {tdir}; rerun the slip stage with --save_track_points "
            "before gate-threshold replay."
        )

    vsuite = _variant_suite(suite, sweep, value)
    df = pd.read_csv(seed_dir / "per_clip.csv")
    rows = []
    for _, row in df.iterrows():
        tracks = _load_tracks(_track_file_for_row(row, tdir))
        gen_w = int(row["generated_width"]) if "generated_width" in row else suite.output_width
        omega_c_gt = float(row["omega_c_gt"])
        omega_p = float(row["omega_p"])
        slip_gt = float(row["slip_gt"])
        est = estimate_omega_c(tracks, vsuite, gen_w, omega_c_gt=omega_c_gt)
        omega_raw = est.omega_c_abs
        omega_cal = omega_raw / max(c_suite, 1e-12) if np.isfinite(omega_raw) else float("nan")
        rpm_phys = _row_physical_rpm(row, suite)

        rec = dict(row)
        rec.update({
            "rpm": rpm_phys,
            "omega_c_est_raw": float(omega_raw),
            "omega_c_est_calibrated": float(omega_cal),
            "R_T_est_calibrated": (
                float(omega_cal / max(omega_p, 1e-9))
                if np.isfinite(omega_cal) else float("nan")
            ),
            "slip_est_calibrated": (
                invert_s_c(float(omega_cal), omega_p, suite.theta_rad)
                if np.isfinite(omega_cal) else float("nan")
            ),
            "R_T_gt": float(r_t_from_sc(slip_gt, suite.theta_rad)),
            "passed_plausibility": bool(est.passed_plausibility),
            "passed_gt_near": bool(est.passed_gt_near)
                if est.passed_gt_near is not None else False,
            "direction_consistent": bool(est.direction_consistent),
            "n_tracks_kept": int(est.n_tracks_kept),
            "n_tracks_total": int(est.n_tracks_total),
            "sign_majority_frac": float(est.sign_majority_frac),
        })
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    summary = summarize_slip_eval(out_df, suite_cfg=vsuite, is_sweep=is_sweep, seed=seed)
    summary["seed"] = int(seed)
    summary["c_suite"] = float(c_suite)
    return summary


def run_gate_sweeps(args, suite, seed_dirs: Iterable[Path], is_sweep: bool) -> list[dict]:
    rows: list[dict] = []
    sweep_values = {
        "min_track_length": [float(v) for v in args.track_length_values],
        "min_track_fit_r2": args.fit_r2_values,
        "plausibility_omega_c_factor": args.plausibility_factor_values,
    }
    for sweep, values in sweep_values.items():
        for value in values:
            for seed_dir in seed_dirs:
                seed = _seed_from_dir(seed_dir)
                c_suite = _summary_c_suite(seed_dir, suite.load_calibration())
                summary = _replay_gate_seed(
                    seed_dir, suite, sweep, float(value), c_suite, is_sweep,
                )
                rows.append(_record(sweep, float(value), seed, summary))
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", required=True, choices=["real", "synthetic"])
    p.add_argument("--stage_dir", required=True, type=Path,
                   help="Directory containing seed_*/per_clip.csv")
    p.add_argument("--output_dir", type=Path, default=None)
    p.add_argument("--stage_kind", choices=["auto", "slip_sweep", "slip_test"],
                   default="auto")
    p.add_argument("--skip_c_suite", action="store_true")
    p.add_argument("--skip_gate_sweeps", action="store_true")
    p.add_argument("--c_suite_multipliers", type=_parse_floats,
                   default=_parse_floats("0.8,0.9,1.0,1.1,1.2"))
    p.add_argument("--track_length_values", type=_parse_ints,
                   default=_parse_ints("8,10,12,15,18"))
    p.add_argument("--fit_r2_values", type=_parse_floats,
                   default=_parse_floats("0.50,0.60,0.70,0.80,0.90"))
    p.add_argument("--plausibility_factor_values", type=_parse_floats,
                   default=_parse_floats("1.2,1.5,2.0,2.5,3.0"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    suite = get_suite(args.suite)
    seed_dirs = _seed_dirs(args.stage_dir)
    is_sweep = _stage_is_sweep(args.stage_dir, args.stage_kind)
    out_dir = args.output_dir or (args.stage_dir / "e1_sensitivity")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "suite": args.suite,
        "stage_dir": str(args.stage_dir.resolve()),
        "stage_kind": "slip_sweep" if is_sweep else "slip_test",
        "seed_dirs": [str(p) for p in seed_dirs],
        "c_suite_multipliers": args.c_suite_multipliers,
        "track_length_values": args.track_length_values,
        "fit_r2_values": args.fit_r2_values,
        "plausibility_factor_values": args.plausibility_factor_values,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(meta, f, indent=2)

    if not args.skip_c_suite:
        c_rows = run_c_suite_sweep(args, suite, seed_dirs, is_sweep)
        _write_tables(c_rows, out_dir / "c_suite_sweep")
        print(f"[e1] wrote c-suite sweep tables under {out_dir}")

    if not args.skip_gate_sweeps:
        try:
            g_rows = run_gate_sweeps(args, suite, seed_dirs, is_sweep)
        except FileNotFoundError as e:
            print(f"[e1] gate sweeps skipped: {e}")
            print("[e1] c-suite sweep is still valid from per_clip.csv.")
        else:
            _write_tables(g_rows, out_dir / "gate_sweep")
            print(f"[e1] wrote gate sweep tables under {out_dir}")


if __name__ == "__main__":
    main()
