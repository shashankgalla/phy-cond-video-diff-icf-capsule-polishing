"""Suite presets for the unified evaluation pipeline.

The two suites differ in:
  * dataset (synthetic-q4 vs real polishing)
  * YOLO weights and orbit calibration
  * sweep slip grid (synthetic varies broadly, real stays in the
    experimentally-true 0.92–0.98 band)

Both suites share:
  * model-space RPM grid {10, 20, 30, 40} (real ``raw_rpm`` of 21/48/78/108
    is normalized to the same grid via ``PolishingVideoDataset.RPM_*``)
  * num_frames=30 at fps=100  (0.30 s clips)
  * generated video width × height = 480 × 48
  * sweep dimensions: 4 scenes × 4 rpm × 4 slip = 64 cells

Per-suite ω_c calibration constant ``c_suite`` is fitted offline by
``cli/fit_calibration.py`` and stored at ``calibration_path``. The slip
evaluation drivers load it and divide raw ω_c estimates by ``c_suite`` so
all reported numbers absorb the small (<0.05 rad/s) systematic camera-
projection bias that you measured on real videos.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import json
import math


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class OrbitCalibration:
    """Source-frame orbit geometry, scaled to the generated video at runtime.

    The scaling rule is ``scale_x = generated_width / source_width`` applied
    to ``x_min``, ``x_max``, ``x_center`` and ``orbit_radius_px`` before they
    are fed to ``arccos((x − x_c) / R)``.
    """

    source_width: int
    x_min: float
    x_max: float
    fps: float = 100.0
    theta_deg: float = 45.0

    @property
    def x_center(self) -> float:
        return 0.5 * (self.x_min + self.x_max)

    @property
    def orbit_radius_px(self) -> float:
        return 0.5 * (self.x_max - self.x_min)

    @property
    def theta_rad(self) -> float:
        return math.radians(self.theta_deg)

    def scale_to(self, target_width: int) -> dict:
        scale_x = float(target_width) / float(max(self.source_width, 1))
        return {
            "scale_x": scale_x,
            "source_width": float(self.source_width),
            "target_width": float(target_width),
            "x_min": self.x_min * scale_x,
            "x_max": self.x_max * scale_x,
            "x_center": self.x_center * scale_x,
            "orbit_radius_px": max(self.orbit_radius_px * scale_x, 1e-6),
        }


@dataclass
class TrackingConfig:
    """Robustness gates applied by ``tracking.estimate_omega_c``."""

    yolo_conf_threshold: float = 0.40       # raised from 0.25 to fight YOLO domain shift
    track_thresh: float = 0.30
    high_thresh: float = 0.40
    match_thresh: float = 0.30
    low_thresh: float = 0.10
    track_buffer: int = 50
    min_track_length_frac: float = 0.5      # ≥ 50 % of clip frames
    min_track_length_abs: int = 8           # never below 8 frames
    min_theta_range_rad: float = 0.10       # require non-trivial arc
    singularity_u_threshold: float = 0.95   # |u| above this near orbit ends
    max_singularity_frac: float = 0.50      # reject if >50% of points there
    min_track_fit_r2: float = 0.70          # arccos linear-fit quality gate
    min_sign_majority_frac: float = 0.70    # ≥70% tracks share sign of slope
    cross_track_mad_factor: float = 2.0     # outlier rejection across tracks
    plausibility_omega_c_factor: float = 2.0  # 2× plausibility window
    gt_near_kappa: float = 0.5              # |Δω| ≤ κ·ω_c_gt for GT-near gate

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SuiteConfig:
    """Everything an evaluator needs to evaluate a model on one experimental
    suite.

    RPM bookkeeping (important!)
    ----------------------------
    The model is trained on a *normalized* RPM scale where RPM_MIN=10 and
    RPM_MAX=40 — i.e. "model-space" RPM. The actual experimental rotational
    speeds are {21, 48, 78, 108}, and **kinematics (ω_p, ω_c_gt) MUST use
    the physical RPM**, not the model-space label. The dataset's CSV has
    a ``rpm`` column with the model-space value and (for synthetic) a
    ``raw_rpm`` column with the physical value.

    ``rpm_grid``  is the list of model-space sweep RPMs used for conditioning
    ``rpm_model_to_physical``  is the lookup used at kinematics time
    """

    name: str
    metadata_csv: Path
    yolo_weights: Path
    orbit: OrbitCalibration
    tracking: TrackingConfig
    rpm_grid: list[int]
    rpm_model_to_physical: dict[int, int]
    slip_grid: list[float]
    n_scenes: int
    num_frames: int = 30
    frame_stride: int = 1
    output_width: int = 480
    output_height: int = 48
    crop_width: int = 480
    crop_height: int = 48
    resize_factor: float = 1.0
    cfg_scale: float = 1.5
    pretrained_model_path: str = "stabilityai/stable-video-diffusion-img2vid-xt"
    calibration_path: Optional[Path] = None  # JSON written by fit_calibration.py

    @property
    def fps(self) -> float:
        return self.orbit.fps

    @property
    def theta_rad(self) -> float:
        return self.orbit.theta_rad

    @property
    def n_sweep_cells(self) -> int:
        return self.n_scenes * len(self.rpm_grid) * len(self.slip_grid)

    def physical_rpm(self, model_rpm: int | float) -> float:
        """Translate model-space RPM to physical RPM. Falls back to identity
        (with a warning print) for any model_rpm not in the lookup table."""
        key = int(round(float(model_rpm)))
        if key in self.rpm_model_to_physical:
            return float(self.rpm_model_to_physical[key])
        # Fallback: linear extrapolation from the lookup table extremes,
        # better than silently mis-computing kinematics.
        keys = sorted(self.rpm_model_to_physical)
        lo_m, hi_m = keys[0], keys[-1]
        lo_p = self.rpm_model_to_physical[lo_m]
        hi_p = self.rpm_model_to_physical[hi_m]
        if hi_m == lo_m:
            return float(lo_p)
        slope = (hi_p - lo_p) / (hi_m - lo_m)
        return float(lo_p + slope * (key - lo_m))

    @property
    def physical_rpm_grid(self) -> list[float]:
        return [self.physical_rpm(r) for r in self.rpm_grid]

    def load_calibration(self) -> float:
        """Load fitted c_suite, defaulting to 1.0 if no calibration on disk."""
        if self.calibration_path is None or not Path(self.calibration_path).exists():
            return 1.0
        with open(self.calibration_path) as f:
            return float(json.load(f).get("c_suite", 1.0))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "metadata_csv": str(self.metadata_csv),
            "yolo_weights": str(self.yolo_weights),
            "orbit": asdict(self.orbit),
            "tracking": self.tracking.to_dict(),
            "rpm_grid": list(self.rpm_grid),
            "rpm_model_to_physical": dict(self.rpm_model_to_physical),
            "physical_rpm_grid": self.physical_rpm_grid,
            "slip_grid": list(self.slip_grid),
            "n_scenes": self.n_scenes,
            "num_frames": self.num_frames,
            "frame_stride": self.frame_stride,
            "output_width": self.output_width,
            "output_height": self.output_height,
            "crop_width": self.crop_width,
            "crop_height": self.crop_height,
            "resize_factor": self.resize_factor,
            "cfg_scale": self.cfg_scale,
            "pretrained_model_path": self.pretrained_model_path,
            "calibration_path": str(self.calibration_path)
                if self.calibration_path else None,
            "fps": self.fps,
            "theta_rad": self.theta_rad,
            "n_sweep_cells": self.n_sweep_cells,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Presets — overridable via cli flags, but these are the contracted defaults.
# ─────────────────────────────────────────────────────────────────────────────

_YOLO_DIR = REPO_ROOT / "slip_analysis" / "method_b_centroid_tracking"
_CALIB_DIR = REPO_ROOT / "scripts" / "eval" / "calibration"

# Both suites share the same model-space → physical RPM mapping. This is
# the experimental setpoint of the V-groove polishing rig; the model is
# trained on RPM normalized to [0, 1] over model-space {10, 20, 30, 40}.
_RPM_MODEL_TO_PHYSICAL = {10: 21, 20: 48, 30: 78, 40: 108}

SUITES: dict[str, SuiteConfig] = {
    "synthetic": SuiteConfig(
        name="synthetic",
        metadata_csv=REPO_ROOT / "data_synthetic_q4" / "test.csv",
        # Q4 synthetic videos already 480 wide → source_width matches.
        yolo_weights=_YOLO_DIR / "models" / "yolo11n_q4_100img_best.pt",
        orbit=OrbitCalibration(source_width=480, x_min=40.0, x_max=440.0,
                               fps=100.0, theta_deg=45.0),
        tracking=TrackingConfig(),
        rpm_grid=[10, 20, 30, 40],
        rpm_model_to_physical=dict(_RPM_MODEL_TO_PHYSICAL),
        slip_grid=[0.20, 0.40, 0.60, 0.80],
        n_scenes=4,
        calibration_path=_CALIB_DIR / "synthetic.json",
    ),
    "real": SuiteConfig(
        name="real",
        metadata_csv=REPO_ROOT / "data" / "test.csv",
        # Real-camera frames were calibrated at 2040 wide; generated videos
        # come out at 480 wide and ``orbit.scale_to(480)`` rescales the
        # offline x_min/x_max onto the generated pixel grid.
        yolo_weights=_YOLO_DIR / "models" / "best.pt",
        orbit=OrbitCalibration(source_width=2040, x_min=121.0, x_max=1937.0,
                               fps=100.0, theta_deg=45.0),
        tracking=TrackingConfig(),
        rpm_grid=[10, 20, 30, 40],
        rpm_model_to_physical=dict(_RPM_MODEL_TO_PHYSICAL),
        slip_grid=[0.92, 0.94, 0.96, 0.98],
        n_scenes=4,
        calibration_path=_CALIB_DIR / "real.json",
    ),
}


def get_suite(name: str) -> SuiteConfig:
    if name not in SUITES:
        raise KeyError(f"Unknown suite '{name}'. Known: {sorted(SUITES)}")
    return SUITES[name]
