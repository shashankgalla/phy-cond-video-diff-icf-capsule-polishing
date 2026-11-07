"""Infer evaluation suite + metadata CSV from final checkpoint folder names.

Convention (CVPR workshop repo):
  * ``synthetic_q4_*loso_holdout{10|20|30|40}*`` → synthetic suite, synthetic LOSO fold
  * ``synthetic_q4_*`` (non-LOSO) → synthetic suite, ``data_synthetic_q4/test.csv``
  * ``*loso_holdout{10|20|30|40}*`` → real suite, real LOSO fold
                                    (contains **only** held-out RPM clips — unseen speed)
  * everything else              → real suite, ``data/test.csv``

LOSO splits:
  * real:      ``experiment_suites/A1_loso_100ep_20260426/split_data/``
  * synthetic: ``experiment_suites/synthetic_q4_loso_100ep_20260504/split_data/``
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

from scripts.eval.suites import SuiteConfig, get_suite

REPO = Path(__file__).resolve().parents[2]

LOSO_SPLIT_ROOT_REAL = (
    REPO / "experiment_suites" / "A1_loso_100ep_20260426" / "split_data"
)
LOSO_SPLIT_ROOT_SYNTHETIC = (
    REPO / "experiment_suites" / "synthetic_q4_loso_100ep_20260504" / "split_data"
)

_LOSO_RE = re.compile(r"loso_holdout(\d+)", re.IGNORECASE)
_LONGT_RE = re.compile(r"longT", re.IGNORECASE)


def infer_frame_stride(model_dir: Path) -> int:
    """Return 10 for long-temporal models (trained at frame_stride=10), else 1."""
    return 10 if _LONGT_RE.search(model_dir.name) else 1


def infer_suite_kind(model_dir: Path) -> str:
    name = model_dir.name.lower()
    if name.startswith("synthetic_q4"):
        return "synthetic"
    return "real"


def infer_metadata_csv(model_dir: Path) -> Path | None:
    """Return fold-specific ``test.csv`` for LOSO models; ``None`` = use preset.

    Routes synthetic_q4 LOSO models to the synthetic LOSO splits — without this
    they would be evaluated against the real LOSO test.csv (different videos,
    so the dataset would either fail to load or produce nonsense metrics).
    """
    name = model_dir.name
    m = _LOSO_RE.search(name)
    if not m:
        return None
    holdout = int(m.group(1))
    root = (
        LOSO_SPLIT_ROOT_SYNTHETIC if name.lower().startswith("synthetic_q4")
        else LOSO_SPLIT_ROOT_REAL
    )
    csv_path = root / f"holdout_{holdout}" / "test.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"LOSO split missing for holdout_{holdout}: {csv_path}"
        )
    return csv_path.resolve()


def resolve_suite_config(model_dir: Path, *,
                         suite: str | None = None,
                         metadata_csv: Path | None = None) -> SuiteConfig:
    """Build the ``SuiteConfig`` actually used for this checkpoint."""
    kind = suite or infer_suite_kind(model_dir)
    base = get_suite(kind)
    csv_override = metadata_csv
    if csv_override is None:
        csv_override = infer_metadata_csv(model_dir)
    if csv_override is not None:
        csv_override = Path(csv_override).resolve()
        if not csv_override.exists():
            raise FileNotFoundError(f"metadata_csv not found: {csv_override}")
        return replace(base, metadata_csv=csv_override)
    return base


def describe_profile(model_dir: Path) -> dict:
    """Human-readable dict for logging / ``model_summary.json``."""
    kind = infer_suite_kind(model_dir)
    meta = infer_metadata_csv(model_dir)
    return {
        "model_dir": str(model_dir.resolve()),
        "suite_kind": kind,
        "metadata_csv": str(meta) if meta else str(get_suite(kind).metadata_csv),
        "is_loso": meta is not None,
        "loso_holdout_rpm_model_space": int(_LOSO_RE.search(model_dir.name).group(1))
        if _LOSO_RE.search(model_dir.name) else None,
        "frame_stride": infer_frame_stride(model_dir),
    }
