"""Model loading + per-clip / per-cell video generation.

Wraps the inference path that already exists in ``scripts/eval_videos.py``
behind a thin, testable surface. The new evaluators import this module
instead of the older script so that:

  * a single model load is reused across all stages (perceptual, slip
    test, slip sweep) for one (model_dir, suite, seed)
  * generation is deterministic given (seed, scene_idx, rpm, slip)
  * we never silently fall back to a different conditioning_mode
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Iterable
import sys

import imageio
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LoadedModel:
    """Bundle of objects needed for inference. Mirrors what eval_videos.py
    pulls out of ``load_model_for_eval`` but keeps it organized."""

    pipeline: object
    physics_mlp: object
    conditioning_mode: str
    rpm_film: Optional[object]
    weight_dtype: torch.dtype
    device: torch.device

    @property
    def unet(self):
        return self.pipeline.unet

    @property
    def vae(self):
        return self.pipeline.vae

    @property
    def image_encoder(self):
        return self.pipeline.image_encoder

    @property
    def feature_extractor(self):
        return self.pipeline.feature_extractor


def load_model(checkpoint_dir: Path, suite_cfg, *,
               device: Optional[str] = None,
               dtype: torch.dtype = torch.float16) -> LoadedModel:
    """Load model from checkpoint, applying suite-specific defaults.

    The caller is responsible for choosing which checkpoint subdir to use
    (commonly ``<model_dir>/final``).
    """
    from generate import load_model as _load  # legacy loader
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    pipeline, physics_mlp = _load(
        str(checkpoint_dir),
        suite_cfg.pretrained_model_path,
        device=str(dev),
        dtype=dtype,
    )
    conditioning_mode = getattr(pipeline, "conditioning_mode", "cross_attn")
    rpm_film = getattr(pipeline, "rpm_film", None)
    if rpm_film is not None:
        rpm_film = rpm_film.to(dev, dtype=torch.float32).eval()

    pipeline.unet.eval()
    physics_mlp.eval()
    return LoadedModel(
        pipeline=pipeline,
        physics_mlp=physics_mlp,
        conditioning_mode=conditioning_mode,
        rpm_film=rpm_film,
        weight_dtype=dtype,
        device=dev,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Video generation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate_video(
    model: LoadedModel,
    cond_image: torch.Tensor,
    physics_params: torch.Tensor,
    *,
    num_frames: int,
    cfg_scale: float,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate one video given the first-frame conditioning image and
    physics params.

    Args:
        cond_image:    [C, H, W] float in [0, 1] (taken from the dataset).
        physics_params: [2] tensor with [rpm_norm, slip_raw].
        seed:           per-cell torch seed. When provided, this also seeds
                        cuda; the model itself is otherwise deterministic.
    Returns:
        gen_uint8:      [T, H, W, 3] uint8 RGB video.
    """
    from eval_videos import generate_for_clip  # reuse production path

    if seed is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    return generate_for_clip(
        model.unet, model.vae, model.image_encoder, model.feature_extractor,
        model.physics_mlp,
        cond_image, physics_params, num_frames, cfg_scale,
        model.device, model.weight_dtype,
        conditioning_mode=model.conditioning_mode,
        rpm_film=model.rpm_film,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test dataset construction
# ─────────────────────────────────────────────────────────────────────────────

def load_test_dataset(suite_cfg):
    """Construct the test-split dataset using the suite's preprocessing
    contract (output_width/height, no augmentation, no random crop)."""
    from dataset import PolishingVideoDataset
    return PolishingVideoDataset(
        metadata_csv=str(suite_cfg.metadata_csv),
        crop_width=suite_cfg.crop_width, crop_height=suite_cfg.crop_height,
        output_width=suite_cfg.output_width, output_height=suite_cfg.output_height,
        resize_factor=suite_cfg.resize_factor,
        no_crop=True,
        clips_per_sample=1,
        augment=False,
        num_frames=suite_cfg.num_frames,
        temporal_subsample=suite_cfg.frame_stride,
        split="test",
    )


def deterministic_scene_indices(test_dataset, n_scenes: int,
                                seed: int = 0) -> list[int]:
    """Pick ``n_scenes`` indices from the test set deterministically.

    Uses evenly-spaced sampling rather than RNG so that the same scenes
    get re-evaluated across model checkpoints.
    """
    n = len(test_dataset)
    if n_scenes >= n:
        return list(range(n))
    step = n / float(n_scenes)
    return [int(round(i * step)) for i in range(n_scenes)]


# ─────────────────────────────────────────────────────────────────────────────
# Video I/O (small, kept here so the CLIs don't need to know about codecs)
# ─────────────────────────────────────────────────────────────────────────────

def save_mp4(frames_uint8: np.ndarray, path: Path, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(path), fps=float(fps), codec="libx264",
        quality=8, macro_block_size=1,
    )
    try:
        for f in frames_uint8:
            writer.append_data(f)
    finally:
        writer.close()


def cell_seed(seed: int, scene_idx: int, rpm_val: int, slip_val: float) -> int:
    """Deterministic per-cell torch seed for the slip sweep.

    Same scheme as ``slip_sweep_eval.py`` so existing reuse_videos
    invocations remain compatible.
    """
    return (
        int(seed) * 10_000_003
        + int(scene_idx) * 401
        + int(rpm_val) * 17
        + int(round(float(slip_val) * 100))
    )
