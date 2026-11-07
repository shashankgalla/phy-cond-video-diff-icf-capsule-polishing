#!/usr/bin/env python3
"""Fit the per-suite ω_c calibration constant.

The expected calibration manifest is a CSV with columns

    video_path,rpm,slip[,generated_width]

Example
-------
    python -m scripts.eval.cli.fit_calibration \\
        --suite real \\
        --calibration_csv calibration/real_clips.csv

Pre-built defaults will land at ``scripts/eval/calibration/<suite>.json``
which is the path consumed by ``SuiteConfig.load_calibration``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.eval.calibrate import fit_c_suite  # noqa: E402
from scripts.eval.suites import get_suite  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", required=True, choices=["real", "synthetic"])
    p.add_argument("--calibration_csv", required=True, type=Path,
                   help="CSV listing video_path,rpm,slip[,generated_width]")
    p.add_argument("--output_path", type=Path, default=None,
                   help="Override calibration JSON output path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    suite = get_suite(args.suite)
    df = pd.read_csv(args.calibration_csv)
    required = {"video_path", "rpm", "slip"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Calibration CSV missing columns: {missing}")
    items = df.to_dict(orient="records")
    out_dir = args.output_path or suite.calibration_path
    result = fit_c_suite(suite, items, output_dir=out_dir)
    print(f"[fit_calibration] suite={args.suite}  c_suite={result['c_suite']:.6f}"
          f"  n_used={result['n_clips_used']}/{result['n_clips_total']}")
    print(f"[fit_calibration] residual_mae before/after: "
          f"{result['residual_mae_before']:.4f} / "
          f"{result['residual_mae_after']:.4f}")
    print(f"[fit_calibration] wrote {out_dir}")


if __name__ == "__main__":
    main()
