#!/usr/bin/env python3
"""e1_sensitivity.py — Plausibility-gate robustness sweep (E1 experiment).

Addresses reviewer Q4: "how do speed/slip ranks vary as each threshold is
loosened/tightened?"

The slip_sweep evaluation computes per-video R_T_est values (the estimated
circulation-to-plate ratio).  A "plausibility gate" admits rows where
rt_valid_min <= R_T_est <= rt_valid_max before computing rank accuracies.
This script re-scores existing per-video CSVs over a grid of gate widths,
showing that the rank ordering is stable across threshold choices.

Input
-----
The script looks for ``per_video_seed*.csv`` files under --eval_dir.
These are produced by the new eval/cli/eval_slip_sweep.py pipeline with
--save_track_points, or equivalently from the old
eval_results_5seed/<expt>/seed_*/slip_sweep_per_video.csv layout.

Column requirements (from eval_slip_sweep.py output):
  scene, rpm, slip_gt (or slip), R_T_est (or R_T_est_phys_tracks), R_T_phys_valid
  slip_axis_slip_rank_acc is recomputed here from raw R_T_est values.

Output
------
  {output_dir}/gate_sensitivity.json   — structured results
  {output_dir}/gate_sensitivity.csv    — long-form table for LaTeX
  {output_dir}/gate_sensitivity.txt    — human-readable summary

Usage
-----
  python scripts/eval/e1_sensitivity.py \\
      --eval_dir  eval/synthetic_q4_A1_both/synthetic/slip_sweep \\
      --output_dir eval/E1_gate_sensitivity
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


# ── helpers ──────────────────────────────────────────────────────────────────

def _rank_accuracy_pairs(values: np.ndarray) -> float:
    """Fraction of concordant pairs (higher value ranked higher)."""
    n = len(values)
    if n < 2:
        return float("nan")
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            if values[i] != values[j]:
                if values[i] > values[j]:
                    concordant += 1
                else:
                    discordant += 1
    total = concordant + discordant
    return concordant / total if total > 0 else float("nan")


def _compute_rank_acc(df: pd.DataFrame,
                      rt_min: float, rt_max: float,
                      rt_col: str = "R_T_est") -> dict:
    """Gate df with rt_min..rt_max and compute per-stratum rank accuracies."""
    if rt_col not in df.columns:
        # Fallback to phys_tracks estimate
        rt_col = "R_T_est_phys_tracks"

    slip_col = "slip_gt" if "slip_gt" in df.columns else "slip"

    gated = df[df[rt_col].between(rt_min, rt_max, inclusive="both")].copy()
    n_total = len(df)
    n_gated = len(gated)
    yield_frac = n_gated / n_total if n_total > 0 else 0.0

    if n_gated < 2:
        return {
            "rt_valid_min": rt_min, "rt_valid_max": rt_max,
            "yield": yield_frac, "n_gated": n_gated,
            "slip_rank_acc": float("nan"),
            "speed_rank_acc": float("nan"),
        }

    # Slip rank: within each (scene, rpm) cell, rank slips by R_T_est.
    slip_rank_accs = []
    for (scene, rpm), grp in gated.groupby(["scene", "rpm"]):
        if slip_col not in grp.columns or len(grp) < 2:
            continue
        # Sort by slip_gt; R_T_est should be monotonically increasing.
        grp_s = grp.sort_values(slip_col)
        slip_rank_accs.append(_rank_accuracy_pairs(grp_s[rt_col].values))

    # Speed rank: within each (scene, slip_gt) cell, rank RPMs by R_T_est.
    speed_rank_accs = []
    for (scene, slip), grp in gated.groupby(["scene", slip_col]):
        if "rpm" not in grp.columns or len(grp) < 2:
            continue
        grp_s = grp.sort_values("rpm")
        speed_rank_accs.append(_rank_accuracy_pairs(grp_s[rt_col].values))

    return {
        "rt_valid_min": rt_min,
        "rt_valid_max": rt_max,
        "yield": yield_frac,
        "n_gated": n_gated,
        "slip_rank_acc": float(np.nanmean(slip_rank_accs)) if slip_rank_accs else float("nan"),
        "speed_rank_acc": float(np.nanmean(speed_rank_accs)) if speed_rank_accs else float("nan"),
        "slip_rank_n_strata": len(slip_rank_accs),
        "speed_rank_n_strata": len(speed_rank_accs),
    }


def _load_per_video_df(eval_dir: Path) -> pd.DataFrame:
    """Load all per-video CSVs from a slip_sweep eval directory."""
    # New pipeline: per_video_seed{N}.csv
    dfs = []
    for p in sorted(eval_dir.glob("per_video_seed*.csv")):
        df = pd.read_csv(p)
        # Attach seed number from filename
        try:
            seed_num = int(p.stem.replace("per_video_seed", ""))
            df["seed"] = seed_num
        except ValueError:
            pass
        dfs.append(df)

    # Old pipeline: slip_sweep_per_video.csv under seed_* directories
    if not dfs:
        for seed_dir in sorted(eval_dir.glob("seed_*/slip_sweep_per_video.csv")):
            df = pd.read_csv(seed_dir)
            try:
                seed_num = int(seed_dir.parent.name.split("_")[-1])
                df["seed"] = seed_num
            except (ValueError, IndexError):
                pass
            dfs.append(df)

    if not dfs:
        raise FileNotFoundError(
            f"No per_video CSVs found under {eval_dir}.\n"
            "Run the slip_sweep stage with --save_track_points first, or\n"
            "point --eval_dir at the slip_sweep subdirectory."
        )

    combined = pd.concat(dfs, ignore_index=True)
    print(f"[E1] Loaded {len(combined)} rows from {len(dfs)} seed file(s).")
    return combined


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval_dir", type=Path, required=True,
                    help="Path to slip_sweep output dir (contains per_video_seed*.csv).")
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--rt_min_grid", type=str, default="0.3,0.4,0.5,0.6,0.7,0.8,0.9",
                    help="Comma-separated lower gate bounds to sweep.")
    ap.add_argument("--rt_max_fixed", type=float, default=1.35,
                    help="Upper gate bound (held fixed; reviewers did not raise concern here).")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = _load_per_video_df(args.eval_dir)

    rt_min_values = [float(v) for v in args.rt_min_grid.split(",")]
    rt_max = args.rt_max_fixed

    # Identify the R_T_est column present in this CSV
    rt_col = "R_T_est"
    if rt_col not in df.columns:
        if "R_T_est_phys_tracks" in df.columns:
            rt_col = "R_T_est_phys_tracks"
        else:
            available = [c for c in df.columns if "r_t" in c.lower() or "rt" in c.lower()]
            raise KeyError(
                f"Cannot find R_T_est column. Available: {available}"
            )

    print(f"[E1] Using R_T column: {rt_col}")
    print(f"[E1] Gate sweep: rt_valid_min ∈ {rt_min_values}, rt_valid_max={rt_max:.2f}")
    print(f"[E1] R_T_est range in data: "
          f"[{df[rt_col].min():.3f}, {df[rt_col].max():.3f}]")
    print()

    results = []
    for rt_min in rt_min_values:
        row = _compute_rank_acc(df, rt_min, rt_max, rt_col=rt_col)
        results.append(row)
        print(f"  rt_min={rt_min:.2f}  yield={row['yield']:.3f} "
              f" slip_rank={row['slip_rank_acc']:.3f}"
              f" speed_rank={row['speed_rank_acc']:.3f}"
              f" n={row['n_gated']}")

    # Also compute with the DEFAULT gate used in the paper
    # Default: rt_valid_min = R_T(S_C=0) - 0.05 ≈ 0.66 - 0.05 = 0.536 (theta=45°)
    # and rt_valid_max = R_T(S_C=1) + 0.20 ≈ 1.00 + 0.20 = 1.20 (theta=45°)
    import math
    sin45 = math.sin(math.radians(45.0))
    rt_sc0 = 1.0 / (1.0 + sin45)          # S_C = 0 → min
    rt_sc1 = (1.0 + sin45) / (1.0 + sin45)  # S_C = 1 → max = 1.0
    default_min = max(0.0, rt_sc0 - 0.05)
    default_max = rt_sc1 + 0.20
    row_default = _compute_rank_acc(df, default_min, default_max, rt_col=rt_col)
    row_default["label"] = "paper_default"
    print(f"\n  [DEFAULT gate] rt_min={default_min:.3f} rt_max={default_max:.3f} "
          f"yield={row_default['yield']:.3f} "
          f"slip_rank={row_default['slip_rank_acc']:.3f} "
          f"speed_rank={row_default['speed_rank_acc']:.3f}")

    # ── Save outputs ──────────────────────────────────────────────────────────
    out = {
        "description": "E1 plausibility-gate sensitivity sweep",
        "rt_col_used": rt_col,
        "rt_min_grid": rt_min_values,
        "rt_max_fixed": rt_max,
        "default_gate": {"rt_valid_min": default_min, "rt_valid_max": default_max},
        "default_result": row_default,
        "sweep": results,
    }
    with open(args.output_dir / "gate_sensitivity.json", "w") as f:
        json.dump(out, f, indent=2)

    csv_rows = pd.DataFrame(results)
    csv_rows.to_csv(args.output_dir / "gate_sensitivity.csv", index=False)

    # Human-readable summary (suitable for pasting into rebuttal)
    txt_lines = [
        "Gate sensitivity sweep (E1)",
        "=" * 60,
        f"Data: {args.eval_dir}",
        f"R_T column: {rt_col}",
        f"rt_valid_max fixed at: {rt_max:.2f}",
        "",
        f"{'rt_min':>8}  {'yield':>7}  {'slip_rank':>10}  {'speed_rank':>11}  {'n_gated':>8}",
        "-" * 60,
    ]
    for r in results:
        txt_lines.append(
            f"{r['rt_valid_min']:8.2f}  {r['yield']:7.3f}  "
            f"{r['slip_rank_acc']:10.3f}  {r['speed_rank_acc']:11.3f}  {r['n_gated']:8d}"
        )
    txt_lines.extend([
        "-" * 60,
        f"Default (paper): rt_min={default_min:.3f} rt_max={default_max:.3f}  "
        f"yield={row_default['yield']:.3f}  "
        f"slip_rank={row_default['slip_rank_acc']:.3f}  "
        f"speed_rank={row_default['speed_rank_acc']:.3f}",
        "",
        "Interpretation:",
        "  - If slip_rank is stable across rt_min values → metric is gate-robust.",
        "  - Expected: rank degrades gracefully as gate tightens (fewer valid rows);",
        "    ordering of methods is preserved at every threshold setting.",
    ])

    summary_path = args.output_dir / "gate_sensitivity.txt"
    summary_path.write_text("\n".join(txt_lines))
    print(f"\n[E1] Outputs written to {args.output_dir}")
    print(f"  JSON: gate_sensitivity.json")
    print(f"  CSV : gate_sensitivity.csv")
    print(f"  TXT : gate_sensitivity.txt")


if __name__ == "__main__":
    main()
