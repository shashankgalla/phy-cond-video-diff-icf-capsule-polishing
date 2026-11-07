"""Multi-seed aggregation utilities.

Each per-seed run writes a ``summary.json`` under
``<stage>/seed_<k>/summary.json``. Aggregating across seeds reports
mean ± std for every numeric leaf in those JSONs (perceptual / slip /
axes / health), so reviewers see both central tendency and seed
variability for every reported quantity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import json

import numpy as np


def _flatten(d: dict, prefix: str = "") -> dict[str, float]:
    """Flatten a nested dict to dotted keys, keeping only finite numerics."""
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        elif isinstance(v, (int, float)):
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv):
                out[key] = fv
        # Lists / strings are intentionally skipped — they don't make sense
        # to mean-aggregate over seeds.
    return out


def aggregate_seed_summaries(per_seed_paths: Iterable[Path]) -> dict:
    """Read per-seed JSONs, flatten, and report mean / std / n / values."""
    flat_lists: dict[str, list[float]] = {}
    seed_paths = list(per_seed_paths)
    for p in seed_paths:
        with open(p) as f:
            d = json.load(f)
        flat = _flatten(d)
        for k, v in flat.items():
            flat_lists.setdefault(k, []).append(v)

    out = {
        "n_seeds": len(seed_paths),
        "seed_paths": [str(p) for p in seed_paths],
        "by_metric": {},
    }
    for k, vals in flat_lists.items():
        arr = np.asarray(vals, dtype=np.float64)
        out["by_metric"][k] = {
            "mean": float(np.nanmean(arr)),
            "std": float(np.nanstd(arr, ddof=1)) if arr.size > 1 else 0.0,
            "n": int(arr.size),
            "values": [float(v) for v in arr],
        }
    return out


def write_multiseed_summary(stage_dir: Path, *, glob_pattern: str = "seed_*/summary.json"
                           ) -> Path:
    """Convenience: aggregate every seed_*/summary.json under ``stage_dir``
    and write ``multiseed_summary.json`` next to them."""
    seed_summaries = sorted(stage_dir.glob(glob_pattern))
    if not seed_summaries:
        raise FileNotFoundError(
            f"No per-seed summaries matched {stage_dir / glob_pattern}"
        )
    summary = aggregate_seed_summaries(seed_summaries)
    out_path = stage_dir / "multiseed_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    return out_path
