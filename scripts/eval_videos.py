#!/usr/bin/env python3
"""
eval_videos.py — Comprehensive video evaluation for PhysDiff-Polish.

Two modes
---------
A) Model-based (recommended, matches validate_epoch):
     python scripts/eval_videos.py --checkpoint checkpoints/final

   Loads model → for every test clip uses its first frame as cond image →
   generates video → compares per-frame.  Results are directly comparable
   to the training-time validation numbers.

B) Pre-generated sample comparison (legacy):
     python scripts/eval_videos.py

   Reads saved epoch*_rpm*.mp4 sample videos and compares them to GT clips.
   Note: sample videos use a fixed conditioning image, so PSNR/SSIM will be
   lower than model-based evaluation.

Outputs (saved to --output_dir, default eval_results/):
  - results.csv                per-epoch / per-RPM numbers
  - per_rpm_metrics.png        bar chart of all metrics broken out by RPM
  - per_frame_metrics.png      PSNR / SSIM curves over time (frame index)
  - metrics_over_epochs.png    metrics vs epoch (when --all_epochs)
  - side_by_side/              GT-vs-Gen frame comparison PNGs
  - generated_videos/          generated MP4s (model-based mode only)

Usage
-----
# Model-based (like validate_epoch), final checkpoint:
python scripts/eval_videos.py --checkpoint checkpoints/final

# Model-based, specific epoch:
python scripts/eval_videos.py --checkpoint checkpoints/epoch_50

# Pre-generated sample comparison (legacy):
python scripts/eval_videos.py --epoch 50

# All epochs (pre-generated), save plots:
python scripts/eval_videos.py --all_epochs --output_dir eval_results
"""

import argparse
import sys
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
import cv2
import imageio
import pandas as pd
from PIL import Image
from scipy import stats
from scipy.linalg import sqrtm
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
from skimage.metrics import structural_similarity as skimage_ssim

# ── repository root ────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

# ── device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Lazily-loaded torchvision nets for FVD/FID (see ``clear_perceptual_metric_gpu_cache``).
_R3D_MODEL = None
_R3D_MODEL_DEVICE: torch.device | None = None
_INCEPTION_FEATS_MODEL = None
_INCEPTION_MODEL_DEVICE: torch.device | None = None


def parse_num_clips_arg(value: str) -> int | None:
    """Parse --num_clips, allowing 'all' to mean the full evaluation set."""
    if isinstance(value, int):
        if value <= 0:
            raise argparse.ArgumentTypeError("--num_clips must be > 0 or 'all'")
        return value

    text = str(value).strip().lower()
    if text == "all":
        return None

    try:
        parsed = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--num_clips must be an integer or 'all'") from exc

    if parsed <= 0:
        raise argparse.ArgumentTypeError("--num_clips must be > 0 or 'all'")
    return parsed


# ==============================================================================
# I/O helpers
# ==============================================================================

def _center_crop_and_resize(frame_rgb: np.ndarray, crop_width: int, crop_height: int,
                            width: int, height: int) -> np.ndarray:
    """
    Center-crop then resize a frame to match training dataset preprocessing.
    Training uses random crop of (crop_width × crop_height) from the raw frame,
    then resizes to (width × height).  For deterministic eval we use center crop.
    """
    h, w = frame_rgb.shape[:2]
    cw = min(w, crop_width)
    ch = min(h, crop_height)
    x = (w - cw) // 2
    y = (h - ch) // 2
    cropped = frame_rgb[y:y + ch, x:x + cw]
    resized = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
    return resized


def load_video_frames(path: Path, num_frames: int = 14,
                      width: int = 512, height: int = 128) -> np.ndarray:
    """Load video → uint8 numpy array [T, H, W, 3]."""
    path = Path(path)
    if path.is_dir():
        exts = {".png", ".jpg", ".jpeg"}
        files = sorted(f for f in path.iterdir() if f.suffix.lower() in exts)
        frames = []
        for f in files[:num_frames]:
            img = cv2.imread(str(f))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
            frames.append(img)
    else:
        reader = imageio.get_reader(str(path), "ffmpeg")
        frames = []
        for i, frame in enumerate(reader):
            if i >= num_frames:
                break
            if frame.ndim == 3 and frame.shape[2] == 4:
                frame = frame[:, :, :3]
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
        reader.close()

    if not frames:
        raise ValueError(f"No frames found in {path}")

    arr = np.stack(frames[:num_frames], axis=0)
    if len(arr) < num_frames:
        pad = np.stack([arr[-1]] * (num_frames - len(arr)))
        arr = np.concatenate([arr, pad], axis=0)
    return arr


def collect_gt_clips(metadata_csv: Path, rpms: list[int], num_per_rpm: int,
                     num_frames: int, width: int, height: int,
                     crop_width: int = 736, crop_height: int = 184,
                     ) -> dict[int, list[np.ndarray]]:
    """Return {rpm: [array [T,H,W,3], ...]} from the test split."""
    test_csv = metadata_csv.parent / "test.csv"
    csv_to_use = test_csv if test_csv.exists() else metadata_csv
    if csv_to_use == metadata_csv:
        print("  [warn] data/test.csv not found — using full metadata.csv.")
    else:
        print(f"  Using test split: {csv_to_use.name}  (held-out set)")

    df = pd.read_csv(csv_to_use)
    clips_by_rpm: dict[int, list[np.ndarray]] = {}

    for rpm in rpms:
        rows = df[df["rpm"] == rpm].sample(frac=1, random_state=42)
        if num_per_rpm is not None:
            rows = rows.head(num_per_rpm)
        clips = []
        for _, row in rows.iterrows():
            src = Path(row["source_dir"])
            start = int(row["start_frame"])
            exts = [".png", ".jpg", ".jpeg"]
            all_frames = sorted(f for f in src.iterdir() if f.suffix.lower() in exts)
            chosen = all_frames[start: start + num_frames]
            if not chosen:
                continue
            imgs = []
            for f in chosen:
                img = cv2.imread(str(f))
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = _center_crop_and_resize(img, crop_width, crop_height, width, height)
                imgs.append(img)
            if not imgs:
                continue
            if len(imgs) < num_frames:
                imgs += [imgs[-1]] * (num_frames - len(imgs))
            clips.append(np.stack(imgs[:num_frames], axis=0))
        clips_by_rpm[rpm] = clips if num_per_rpm is None else clips[:num_per_rpm]

    return clips_by_rpm


def collect_gen_videos(gen_dir: Path, epoch: int, rpms: list[int],
                       num_frames: int, width: int, height: int) -> dict[int, np.ndarray]:
    """Return {rpm: array [T,H,W,3]} for pre-generated epoch videos."""
    gen = {}
    for rpm in rpms:
        p = gen_dir / f"epoch{epoch:03d}_rpm{rpm}.mp4"
        if not p.exists():
            p = gen_dir / f"epoch{epoch}_rpm{rpm}.mp4"
        if not p.exists():
            print(f"  [warn] generated video not found: {p}")
            continue
        gen[rpm] = load_video_frames(p, num_frames=num_frames, width=width, height=height)
    return gen


# ==============================================================================
# Model-based generation  (replicates validate_epoch from train.py)
# ==============================================================================

def load_model_for_eval(checkpoint_dir, pretrained_model, device, dtype=torch.float16):
    """Load trained model from checkpoint (same as generate.py load_model)."""
    from generate import load_model
    return load_model(checkpoint_dir, pretrained_model, device=device, dtype=dtype)


@torch.no_grad()
def generate_for_clip(unet, vae, image_encoder, feature_extractor, physics_mlp,
                      cond_image, physics_params, num_frames, cfg_scale,
                      device, weight_dtype,
                      conditioning_mode="cross_attn", rpm_film=None):
    """
    Generate a video using the clip's first frame as conditioning.
    Replicates the exact pipeline from validate_epoch in train.py.

    Args:
        cond_image: tensor [C, H, W] float [0,1] — conditioning image from dataset
        physics_params: tensor [2] — [rpm_norm, slip_raw]
    Returns:
        gen_np: uint8 [T, H, W, 3]
    """
    from model import (
        encode_image_for_svd,
        build_conditioning_hidden_states,
        get_added_time_ids,
    )
    from diffusers import DDIMScheduler

    # Conditioning image: directly from dataset (no uint8 roundtrip)
    cond_tensor = cond_image.unsqueeze(0).to(device)  # [1, C, H, W]

    # CLIP encode
    image_embeddings = encode_image_for_svd(
        image_encoder, feature_extractor, cond_tensor, device, weight_dtype
    )

    # VAE encode conditioning image (deterministic mode, like validate_epoch)
    cond_latent = vae.encode(cond_tensor.to(dtype=weight_dtype)).latent_dist.mode()
    cond_latent = cond_latent * vae.config.scaling_factor

    pp = physics_params.unsqueeze(0).to(device).float()
    encoder_hidden_states, _ = build_conditioning_hidden_states(
        image_embeddings=image_embeddings,
        physics_params=pp,
        conditioning_mode=conditioning_mode,
        physics_mlp=physics_mlp,
        rpm_film=rpm_film,
        weight_dtype=weight_dtype,
    )
    added_time_ids = get_added_time_ids(batch_size=1, dtype=weight_dtype, device=device)

    # DDIM scheduler (same params as train.py)
    infer_scheduler = DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085, beta_end=0.012,
        beta_schedule="scaled_linear",
        prediction_type="v_prediction",
        clip_sample=False, set_alpha_to_one=False,
    )
    infer_scheduler.set_timesteps(25, device=device)

    # Repeat cond latent across frames
    cond_lat_t = cond_latent.unsqueeze(1).expand(1, num_frames, -1, -1, -1).float()

    # Start from noise
    latent_shape = (1, num_frames, cond_latent.shape[1],
                    cond_latent.shape[2], cond_latent.shape[3])
    latents = torch.randn(latent_shape, device=device, dtype=torch.float32)

    # Denoise with CFG
    for t in infer_scheduler.timesteps:
        unet_input = torch.cat([latents, cond_lat_t], dim=2)
        ts = t.unsqueeze(0).to(device) if t.dim() == 0 else t.to(device)

        noise_pred_cond = unet(
            unet_input.to(weight_dtype), ts,
            encoder_hidden_states=encoder_hidden_states,
            added_time_ids=added_time_ids,
        ).sample.float()

        if cfg_scale > 1.0:
            uncond_hidden = torch.zeros_like(encoder_hidden_states)
            noise_pred_uncond = unet(
                unet_input.to(weight_dtype), ts,
                encoder_hidden_states=uncond_hidden,
                added_time_ids=added_time_ids,
            ).sample.float()
            noise_pred = noise_pred_uncond + cfg_scale * (noise_pred_cond - noise_pred_uncond)
        else:
            noise_pred = noise_pred_cond

        latents = infer_scheduler.step(noise_pred, t, latents).prev_sample

    # Decode to pixels
    lat_flat = latents.reshape(-1, *latents.shape[2:])
    decoded = vae.decode(
        lat_flat.to(weight_dtype) / vae.config.scaling_factor,
        num_frames=num_frames,
    ).sample
    gen_frames = decoded.float().clamp(0, 1)

    gen_np = (gen_frames.cpu().permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    return gen_np


def model_based_eval(checkpoint_dir, pretrained_model, metadata_csv,
                     num_clips, num_frames, output_width, output_height,
                     crop_width, crop_height, resize_factor,
                     cfg_scale, output_dir, skip_fid):
    """
    Model-based evaluation: replicates validate_epoch exactly.
    Loads test clips, uses each clip's first frame as conditioning,
    generates video, compares per-frame.
    """
    from dataset import PolishingVideoDataset

    print("\n  Mode: MODEL-BASED (replicates validate_epoch)")
    print(f"  Checkpoint: {checkpoint_dir}")

    # Load model
    print("  Loading model ...")
    pipeline, physics_mlp = load_model_for_eval(
        checkpoint_dir, pretrained_model, device=str(DEVICE), dtype=torch.float16
    )
    unet = pipeline.unet
    vae = pipeline.vae
    image_encoder = pipeline.image_encoder
    feature_extractor = pipeline.feature_extractor
    weight_dtype = torch.float16
    conditioning_mode = getattr(pipeline, "conditioning_mode", "cross_attn")
    rpm_film = getattr(pipeline, "rpm_film", None)
    if rpm_film is not None:
        rpm_film = rpm_film.to(DEVICE, dtype=torch.float32)
        rpm_film.eval()

    print(f"  Conditioning mode: {conditioning_mode}")

    unet.eval()
    physics_mlp.eval()

    # Load test dataset (same preprocessing as training, but no augment)
    print("  Loading test dataset ...")
    test_dataset = PolishingVideoDataset(
        metadata_csv=str(metadata_csv),
        crop_width=crop_width, crop_height=crop_height,
        output_width=output_width, output_height=output_height,
        resize_factor=resize_factor,
        no_crop=True,
        clips_per_sample=1,  # no replication for eval
        augment=False,
        num_frames=num_frames,
        split="test",
    )
    output_width = test_dataset.output_width
    output_height = test_dataset.output_height
    print(f"  Test clips: {len(test_dataset)}")
    print(f"  Eval resolution: {output_width}x{output_height}")

    # Sample uniformly from test set
    total = len(test_dataset)
    if num_clips is None or num_clips >= total:
        indices = list(range(total))
    else:
        step_size = max(1, total // num_clips)
        indices = list(range(0, total, step_size))[:num_clips]

    # Output dirs
    out_dir = Path(output_dir)
    sbs_dir = out_dir / "side_by_side"
    vid_dir = out_dir / "generated_videos"
    sbs_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)

    # ── Per-clip evaluation ──────────────────────────────────────────────
    all_psnrs, all_ssims, all_lpips_vals = [], [], []
    per_frame_psnrs = [[] for _ in range(num_frames)]
    per_frame_ssims = [[] for _ in range(num_frames)]
    per_rpm_metrics: dict[int, dict] = {}  # rpm → {psnrs:[], ssims:[], lpips:[]}

    gt_all_frames, gen_all_frames = [], []   # for FID / FVD

    # LPIPS model (loaded once)
    lpips_fn = None
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(DEVICE).eval()
    except ImportError:
        print("  [warn] lpips not installed, skipping LPIPS")

    print(f"\n  Generating & evaluating {len(indices)} clips ...")
    for clip_i, idx in enumerate(indices):
        sample = test_dataset[idx]
        gt_video = sample["video"]               # [T, C, H, W] float [0,1]
        cond_image = sample["cond_image"]         # [C, H, W] float [0,1]
        physics_params = sample["physics_params"]  # [2] — (rpm_norm, slip_raw)
        fps_val = float(sample.get("fps", 100.0))
        rpm_val = int(round(
            physics_params[0].item()
            * (PolishingVideoDataset.RPM_MAX - PolishingVideoDataset.RPM_MIN)
            + PolishingVideoDataset.RPM_MIN
        ))
        surface = sample["surface_type"]

        # GT → uint8
        gt_np = (gt_video.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)

        # Generate video (uses cond_image directly, like validate_epoch)
        gen_np = generate_for_clip(
            unet, vae, image_encoder, feature_extractor, physics_mlp,
            cond_image, physics_params, num_frames, cfg_scale, DEVICE, weight_dtype,
            conditioning_mode=conditioning_mode,
            rpm_film=rpm_film,
        )

        # Collect all frames for FID/FVD
        for t in range(min(num_frames, len(gt_np), len(gen_np))):
            gt_all_frames.append(gt_np[t])
            gen_all_frames.append(gen_np[t])

        # Per-frame PSNR / SSIM
        clip_psnrs, clip_ssims = [], []
        for t in range(min(num_frames, len(gt_np), len(gen_np))):
            pv = skimage_psnr(gt_np[t], gen_np[t], data_range=255)
            sv = skimage_ssim(gt_np[t], gen_np[t], channel_axis=-1, data_range=255)
            clip_psnrs.append(pv)
            clip_ssims.append(sv)
            all_psnrs.append(pv)
            all_ssims.append(sv)
            per_frame_psnrs[t].append(pv)
            per_frame_ssims[t].append(sv)

        # Per-frame LPIPS
        clip_lpips = []
        if lpips_fn is not None:
            with torch.no_grad():
                for t in range(min(num_frames, len(gt_np), len(gen_np))):
                    gt_t = torch.from_numpy(gt_np[t]).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0 * 2 - 1
                    gen_t = torch.from_numpy(gen_np[t]).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0 * 2 - 1
                    lp = lpips_fn(gt_t, gen_t).item()
                    clip_lpips.append(lp)
                    all_lpips_vals.append(lp)

        # Per-RPM aggregation
        if rpm_val not in per_rpm_metrics:
            per_rpm_metrics[rpm_val] = {"psnrs": [], "ssims": [], "lpips": []}
        per_rpm_metrics[rpm_val]["psnrs"].extend(clip_psnrs)
        per_rpm_metrics[rpm_val]["ssims"].extend(clip_ssims)
        per_rpm_metrics[rpm_val]["lpips"].extend(clip_lpips)

        # Save side-by-side frames (first, middle, last)
        for t_idx in [0, num_frames // 2, num_frames - 1]:
            if t_idx < len(gt_np) and t_idx < len(gen_np):
                sbs = np.concatenate([gt_np[t_idx], gen_np[t_idx]], axis=1)
                fname = sbs_dir / f"clip{clip_i:03d}_rpm{rpm_val}_{surface}_frame{t_idx:02d}_GTvsGen.png"
                Image.fromarray(sbs).save(str(fname))

        # Save generated video
        vid_path = vid_dir / f"clip{clip_i:03d}_rpm{rpm_val}_{surface}.mp4"
        writer = imageio.get_writer(str(vid_path), fps=fps_val, codec="libx264")
        for f in gen_np:
            writer.append_data(f)
        writer.close()

        mean_psnr = float(np.mean(clip_psnrs))
        mean_ssim = float(np.mean(clip_ssims))
        lpips_str = f" LPIPS={np.mean(clip_lpips):.4f}" if clip_lpips else ""
        print(f"    Clip {clip_i+1:3d}/{len(indices)} | RPM={rpm_val:2d} {surface:7s} | PSNR={mean_psnr:.2f}  SSIM={mean_ssim:.4f}{lpips_str}")

    # ── Aggregate metrics ────────────────────────────────────────────────
    psnr_mean, psnr_lo, psnr_hi = _bootstrap_ci(all_psnrs)
    ssim_mean, ssim_lo, ssim_hi = _bootstrap_ci(all_ssims)
    results = {
        "n_clips": len(indices),
        "num_frames": num_frames,
        "width": output_width,
        "height": output_height,
        "psnr_mean": psnr_mean,
        "psnr_std": float(np.std(all_psnrs)) if all_psnrs else float("nan"),
        "psnr_ci_lo": psnr_lo,
        "psnr_ci_hi": psnr_hi,
        "ssim_mean": ssim_mean,
        "ssim_std": float(np.std(all_ssims)) if all_ssims else float("nan"),
        "ssim_ci_lo": ssim_lo,
        "ssim_ci_hi": ssim_hi,
    }
    if all_lpips_vals:
        lp_mean, lp_lo, lp_hi = _bootstrap_ci(all_lpips_vals)
        results["lpips_mean"] = lp_mean
        results["lpips_std"] = float(np.std(all_lpips_vals))
        results["lpips_ci_lo"] = lp_lo
        results["lpips_ci_hi"] = lp_hi

    # FID (frame-level)
    if not skip_fid and len(gt_all_frames) > 1:
        print("\n  Computing FID (frame-level, Inception-v3) ...")
        gt_arr = np.stack(gt_all_frames)
        gen_arr = np.stack(gen_all_frames)
        results["fid"] = compute_fid_frames(gt_arr, gen_arr)
    else:
        results["fid"] = float("nan")

    # FVD proxy
    print("  Computing FVD proxy ...")
    # Need to re-stack as [N_clips, T, H, W, 3]
    gt_vids_list, gen_vids_list = [], []
    for clip_i, idx in enumerate(indices):
        sample = test_dataset[idx]
        gt_video = sample["video"]
        gt_np = (gt_video.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
        gt_vids_list.append(gt_np)
    # Re-read generated videos from saved mp4s
    for clip_i, idx in enumerate(indices):
        sample = test_dataset[idx]
        rpm_val = int(round(
            sample["physics_params"][0].item()
            * (PolishingVideoDataset.RPM_MAX - PolishingVideoDataset.RPM_MIN)
            + PolishingVideoDataset.RPM_MIN
        ))
        surface = sample["surface_type"]
        vid_path = vid_dir / f"clip{clip_i:03d}_rpm{rpm_val}_{surface}.mp4"
        gen_vid = load_video_frames(vid_path, num_frames=num_frames, width=output_width, height=output_height)
        gen_vids_list.append(gen_vid)

    if len(gt_vids_list) > 1:
        gt_stack = np.stack(gt_vids_list)
        gen_stack = np.stack(gen_vids_list)
        fvd_val, fvd_lo, fvd_hi = compute_fvd_i3d(gt_stack, gen_stack, return_ci=True)
        results["fvd"] = fvd_val
        results["fvd_ci_lo"] = fvd_lo
        results["fvd_ci_hi"] = fvd_hi

        # Temporal metrics
        gt_temporal = compute_temporal_metrics(gt_stack)
        gen_temporal = compute_temporal_metrics(gen_stack)
        for k, v in gt_temporal.items():
            results[f"gt_{k}"] = v
        for k, v in gen_temporal.items():
            results[f"gen_{k}"] = v
    else:
        results["fvd"] = float("nan")

    # Physics metrics (need gen_by_rpm — group generated videos by RPM;
    # keep all clips per RPM so compute_physics_metrics can bootstrap RDC/CRC)
    gen_by_rpm: dict[int, list] = {}
    for clip_i, idx in enumerate(indices):
        sample = test_dataset[idx]
        rpm_val = int(round(
            sample["physics_params"][0].item()
            * (PolishingVideoDataset.RPM_MAX - PolishingVideoDataset.RPM_MIN)
            + PolishingVideoDataset.RPM_MIN
        ))
        gen_by_rpm.setdefault(rpm_val, []).append(gen_vids_list[clip_i])
    if len(gen_by_rpm) > 2:
        print("  Computing physics metrics ...")
        results.update(compute_physics_metrics(gen_by_rpm))

    return results, per_frame_psnrs, per_frame_ssims, per_rpm_metrics


# ==============================================================================
# Metric helpers
# ==============================================================================

def to_tensor(arr: np.ndarray) -> torch.Tensor:
    """uint8 [T,H,W,3] → float32 [T,3,H,W] in [0,1]."""
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0


def _bootstrap_ci(values, n_resamples: int = 1000, confidence: float = 0.95,
                  seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap over a 1-D array of per-clip metric values.

    Returns (mean, ci_low, ci_high). Falls back to (mean, mean, mean) when
    the sample has < 2 finite entries.
    """
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    if arr.size < 2:
        v = float(arr[0])
        return v, v, v
    rng = np.random.default_rng(seed)
    n = arr.size
    idx = rng.integers(0, n, size=(n_resamples, n))
    samples = arr[idx].mean(axis=1)
    lo_q = (1.0 - confidence) / 2.0
    hi_q = 1.0 - lo_q
    return float(arr.mean()), float(np.quantile(samples, lo_q)), float(np.quantile(samples, hi_q))


def compute_psnr_ssim(gt_videos: np.ndarray, gen_videos: np.ndarray) -> dict:
    """gt_videos, gen_videos: uint8 [N, T, H, W, 3]."""
    psnrs, ssims = [], []
    N, T = gt_videos.shape[:2]
    for n in range(N):
        for t in range(T):
            psnrs.append(skimage_psnr(gt_videos[n, t], gen_videos[n, t], data_range=255))
            ssims.append(skimage_ssim(gt_videos[n, t], gen_videos[n, t], channel_axis=-1, data_range=255))
    return {
        "psnr_mean": float(np.mean(psnrs)), "psnr_std": float(np.std(psnrs)),
        "ssim_mean": float(np.mean(ssims)), "ssim_std": float(np.std(ssims)),
    }


def compute_lpips(gt_videos: np.ndarray, gen_videos: np.ndarray,
                  *, device: torch.device | None = None) -> dict:
    import lpips
    dev = DEVICE if device is None else torch.device(device)
    loss_fn = lpips.LPIPS(net="alex").to(dev).eval()
    N, T, H, W, C = gt_videos.shape
    flat_gt = gt_videos.reshape(N * T, H, W, C)
    flat_gen = gen_videos.reshape(N * T, H, W, C)
    n_pix = N * T
    bs = min(64, max(1, n_pix))
    vals: list[float] = []
    with torch.no_grad():
        for i in range(0, n_pix, bs):
            gt_b = torch.from_numpy(flat_gt[i:i + bs]).permute(0, 3, 1, 2).float().to(dev)
            gen_b = torch.from_numpy(flat_gen[i:i + bs]).permute(0, 3, 1, 2).float().to(dev)
            gt_b = gt_b / 255.0 * 2.0 - 1.0
            gen_b = gen_b / 255.0 * 2.0 - 1.0
            vals.extend(loss_fn(gt_b, gen_b).flatten().tolist())
    return {"lpips_mean": float(np.mean(vals)), "lpips_std": float(np.std(vals))}


def _get_inception_feats_model(device: torch.device):
    global _INCEPTION_FEATS_MODEL, _INCEPTION_MODEL_DEVICE
    dev = torch.device(device)
    if (
        _INCEPTION_FEATS_MODEL is not None
        and _INCEPTION_MODEL_DEVICE is not None
        and _INCEPTION_MODEL_DEVICE != dev
    ):
        del _INCEPTION_FEATS_MODEL
        _INCEPTION_FEATS_MODEL = None
        _INCEPTION_MODEL_DEVICE = None
    if _INCEPTION_FEATS_MODEL is None:
        import torchvision.models as tvm
        m = tvm.inception_v3(weights=tvm.Inception_V3_Weights.DEFAULT,
                             transform_input=False)
        m.fc = torch.nn.Identity()
        _INCEPTION_FEATS_MODEL = m.to(dev).eval()
        _INCEPTION_MODEL_DEVICE = dev
    return _INCEPTION_FEATS_MODEL


def _inception_features(
    frames_uint8: np.ndarray,
    batch_size: int = 32,
    *,
    device: torch.device | None = None,
) -> np.ndarray:
    from torchvision import transforms

    dev = DEVICE if device is None else torch.device(device)
    model = _get_inception_feats_model(dev)

    tfm = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    feats = []
    for i in range(0, len(frames_uint8), batch_size):
        batch = [tfm(Image.fromarray(f)) for f in frames_uint8[i:i+batch_size]]
        batch = torch.stack(batch).to(dev)
        with torch.no_grad():
            f = model(batch)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def _compute_fid_from_feats(feats1, feats2):
    mu1, sig1 = feats1.mean(0), np.cov(feats1, rowvar=False)
    mu2, sig2 = feats2.mean(0), np.cov(feats2, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = sqrtm(sig1 @ sig2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sig1 + sig2 - 2 * covmean))


def compute_fid_frames(
    gt_frames: np.ndarray,
    gen_frames: np.ndarray,
    *,
    device: torch.device | None = None,
) -> float:
    """FID on frame arrays [N, H, W, 3]."""
    dev = DEVICE if device is None else torch.device(device)
    return _compute_fid_from_feats(
        _inception_features(gt_frames, device=dev),
        _inception_features(gen_frames, device=dev),
    )


def compute_fid(
    gt_videos: np.ndarray,
    gen_videos: np.ndarray,
    *,
    device: torch.device | None = None,
) -> float:
    """FID on video arrays [N, T, H, W, 3]."""
    N, T = gt_videos.shape[:2]
    gt_flat = gt_videos.reshape(N * T, *gt_videos.shape[2:])
    gen_flat = gen_videos.reshape(N * T, *gen_videos.shape[2:])
    return compute_fid_frames(gt_flat, gen_flat, device=device)


def _video_flow_features(videos_uint8: np.ndarray) -> np.ndarray:
    feats = []
    for vid in videos_uint8:
        flows = []
        prev = cv2.cvtColor(vid[0], cv2.COLOR_RGB2GRAY)
        for t in range(1, len(vid)):
            curr = cv2.cvtColor(vid[t], cv2.COLOR_RGB2GRAY)
            flow = cv2.calcOpticalFlowFarneback(prev, curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            hist, _ = np.histogram(mag.ravel(), bins=32, range=(0, 20))
            flows.append(hist / (hist.sum() + 1e-8))
            prev = curr
        feats.append(np.stack(flows).mean(0))
    return np.array(feats)


def _compute_fvd_flow_proxy(gt_videos: np.ndarray, gen_videos: np.ndarray) -> float:
    """Legacy optical-flow-histogram FVD proxy (fallback when I3D unavailable)."""
    gt_feats = _video_flow_features(gt_videos)
    gen_feats = _video_flow_features(gen_videos)
    mu1, sig1 = gt_feats.mean(0), np.cov(gt_feats, rowvar=False) + np.eye(gt_feats.shape[1]) * 1e-6
    mu2, sig2 = gen_feats.mean(0), np.cov(gen_feats, rowvar=False) + np.eye(gen_feats.shape[1]) * 1e-6
    diff = mu1 - mu2
    covmean, _ = sqrtm(sig1 @ sig2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sig1 + sig2 - 2 * covmean))


def clear_perceptual_metric_gpu_cache() -> None:
    """Free torchvision nets retained across seeds (prevents VRAM pile-up with diffusion)."""
    global _R3D_MODEL, _R3D_MODEL_DEVICE, _INCEPTION_FEATS_MODEL, _INCEPTION_MODEL_DEVICE
    if _R3D_MODEL is not None:
        del _R3D_MODEL
        _R3D_MODEL = None
    _R3D_MODEL_DEVICE = None
    if _INCEPTION_FEATS_MODEL is not None:
        del _INCEPTION_FEATS_MODEL
        _INCEPTION_FEATS_MODEL = None
    _INCEPTION_MODEL_DEVICE = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_r3d_18(device):
    """Lazy-load torchvision r3d_18 with classification head removed."""
    global _R3D_MODEL, _R3D_MODEL_DEVICE
    dev = torch.device(device)
    if _R3D_MODEL is not None and _R3D_MODEL_DEVICE != dev:
        del _R3D_MODEL
        _R3D_MODEL = None
        _R3D_MODEL_DEVICE = None
    if _R3D_MODEL is None:
        from torchvision.models.video import r3d_18, R3D_18_Weights
        model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
        model.fc = torch.nn.Identity()
        model = model.to(dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _R3D_MODEL = model
        _R3D_MODEL_DEVICE = dev
    return _R3D_MODEL


def _preprocess_for_r3d(videos_uint8: np.ndarray, device) -> torch.Tensor:
    """[N, T, H, W, 3] uint8 → [N, 3, 16, 112, 112] float, Kinetics-normalized."""
    mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)

    x = torch.from_numpy(videos_uint8).to(device).float() / 255.0   # [N, T, H, W, 3]
    x = x.permute(0, 4, 1, 2, 3).contiguous()                        # [N, 3, T, H, W]

    T = x.shape[2]
    if T != 16:
        if T > 16:
            start = (T - 16) // 2
            x = x[:, :, start:start + 16]
        else:
            # Replicate-pad the last frame to reach 16.
            pad = x[:, :, -1:].repeat(1, 1, 16 - T, 1, 1)
            x = torch.cat([x, pad], dim=2)

    x = F.interpolate(x, size=(16, 112, 112), mode="trilinear", align_corners=False)
    x = (x - mean) / std
    return x


def _r3d_features(videos_uint8: np.ndarray, device, batch_size: int = 4) -> np.ndarray:
    model = _load_r3d_18(device)
    feats = []
    for i in range(0, len(videos_uint8), batch_size):
        batch = _preprocess_for_r3d(videos_uint8[i:i + batch_size], device)
        with torch.no_grad():
            f = model(batch)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def _fvd_from_feats(gt_feats: np.ndarray, gen_feats: np.ndarray) -> float:
    D = gt_feats.shape[1]
    mu1, sig1 = gt_feats.mean(0), np.cov(gt_feats, rowvar=False) + np.eye(D) * 1e-6
    mu2, sig2 = gen_feats.mean(0), np.cov(gen_feats, rowvar=False) + np.eye(D) * 1e-6
    diff = mu1 - mu2
    covmean, _ = sqrtm(sig1 @ sig2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sig1 + sig2 - 2 * covmean))


def compute_fvd_i3d(gt_videos: np.ndarray, gen_videos: np.ndarray, device=None,
                    return_ci: bool = False, n_resamples: int = 1000,
                    confidence: float = 0.95, seed: int = 0):
    """
    Real FVD via torchvision r3d_18 (Kinetics-400). Falls back to the legacy
    flow-histogram proxy when torchvision.models.video is unavailable or when
    the sample count is too small for a stable covariance estimate.

    When ``return_ci=True`` returns ``(fvd, ci_low, ci_high)`` computed by
    percentile bootstrap (paired resampling over clip indices on the r3d_18
    feature set). Otherwise returns a single float.
    """
    if device is None:
        device = DEVICE if "DEVICE" in globals() else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    def _fallback():
        v = _compute_fvd_flow_proxy(gt_videos, gen_videos)
        return (v, float("nan"), float("nan")) if return_ci else v

    n_gt, n_gen = len(gt_videos), len(gen_videos)
    if n_gt < 16 or n_gen < 16:
        print(f"  [fvd] n_gt={n_gt}, n_gen={n_gen} < 16 — falling back to flow-histogram proxy")
        return _fallback()

    try:
        import torchvision.models.video  # noqa: F401
    except Exception as e:
        print(f"  [fvd] torchvision video models unavailable ({e}) — flow-histogram fallback")
        return _fallback()

    try:
        gt_feats = _r3d_features(gt_videos, device=device)
        gen_feats = _r3d_features(gen_videos, device=device)
    except Exception as e:
        print(f"  [fvd] r3d_18 feature extraction failed ({e}) — flow-histogram fallback")
        return _fallback()

    fvd = _fvd_from_feats(gt_feats, gen_feats)
    if not return_ci:
        return fvd

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_resamples):
        gi = rng.integers(0, len(gt_feats), size=len(gt_feats))
        fi = rng.integers(0, len(gen_feats), size=len(gen_feats))
        try:
            boots.append(_fvd_from_feats(gt_feats[gi], gen_feats[fi]))
        except Exception:
            continue
    if len(boots) < 2:
        return fvd, float("nan"), float("nan")
    lo_q = (1.0 - confidence) / 2.0
    hi_q = 1.0 - lo_q
    return fvd, float(np.quantile(boots, lo_q)), float(np.quantile(boots, hi_q))


def compute_temporal_metrics(videos_uint8: np.ndarray) -> dict:
    flows_all, smoothness_vals = [], []
    for vid in videos_uint8:
        prev = cv2.cvtColor(vid[0], cv2.COLOR_RGB2GRAY)
        flow_vecs = []
        for t in range(1, len(vid)):
            curr = cv2.cvtColor(vid[t], cv2.COLOR_RGB2GRAY)
            flow = cv2.calcOpticalFlowFarneback(prev, curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            flows_all.append(mag.mean())
            flow_vecs.append(flow.reshape(-1))
            prev = curr
        for i in range(len(flow_vecs) - 1):
            a, b = flow_vecs[i], flow_vecs[i + 1]
            cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
            smoothness_vals.append(cos)
    return {
        "temporal_flow_mean": float(np.mean(flows_all)),
        "temporal_flow_std": float(np.std(flows_all)),
        "temporal_smoothness": float(np.mean(smoothness_vals)) if smoothness_vals else 0.0,
    }


def _mean_flow_mag(vid: np.ndarray) -> float:
    prev = cv2.cvtColor(vid[0], cv2.COLOR_RGB2GRAY)
    mag_sum = 0.0
    for t in range(1, len(vid)):
        curr = cv2.cvtColor(vid[t], cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mag_sum += mag.mean()
        prev = curr
    return mag_sum / max(1, len(vid) - 1)


def compute_physics_metrics(gen_by_rpm: dict, n_resamples: int = 1000,
                            confidence: float = 0.95, seed: int = 0) -> dict:
    """Compute RDC / CRC / SRMS. ``gen_by_rpm`` maps RPM → either a single
    video array [T,H,W,3] or a list of such arrays. When lists are provided
    and at least one RPM has >1 clip, RDC/CRC bootstrap CIs are added.
    """
    per_rpm_dynamics: dict[int, list[float]] = {}
    flat_videos: list[np.ndarray] = []
    for rpm, val in sorted(gen_by_rpm.items()):
        vids = val if isinstance(val, list) else [val]
        vals = [_mean_flow_mag(v) for v in vids]
        per_rpm_dynamics[rpm] = vals
        flat_videos.extend(vids)

    rpms = sorted(per_rpm_dynamics.keys())
    mean_dyn = [float(np.mean(per_rpm_dynamics[r])) for r in rpms]

    if len(rpms) > 2:
        rdc_r, rdc_p = stats.pearsonr(rpms, mean_dyn)
        crc_tau, crc_p = stats.kendalltau(rpms, mean_dyn)
    else:
        rdc_r, rdc_p, crc_tau, crc_p = 0.0, 1.0, 0.0, 1.0

    rdc_lo = rdc_hi = crc_lo = crc_hi = float("nan")
    can_boot = len(rpms) > 2 and any(len(v) > 1 for v in per_rpm_dynamics.values())
    if can_boot:
        rng = np.random.default_rng(seed)
        rdcs, crcs = [], []
        for _ in range(n_resamples):
            resampled = []
            for r in rpms:
                arr = per_rpm_dynamics[r]
                idx = rng.integers(0, len(arr), size=len(arr))
                resampled.append(float(np.mean([arr[i] for i in idx])))
            try:
                rdcs.append(stats.pearsonr(rpms, resampled)[0])
                crcs.append(stats.kendalltau(rpms, resampled)[0])
            except Exception:
                continue
        if len(rdcs) >= 2:
            lo_q = (1.0 - confidence) / 2.0
            hi_q = 1.0 - lo_q
            rdc_lo, rdc_hi = float(np.quantile(rdcs, lo_q)), float(np.quantile(rdcs, hi_q))
            crc_lo, crc_hi = float(np.quantile(crcs, lo_q)), float(np.quantile(crcs, hi_q))

    monotonic, total = 0, 0
    for vid in flat_videos:
        lap = [cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F).var()
               for f in vid]
        for i in range(len(lap) - 1):
            monotonic += int(lap[i + 1] <= lap[i])
            total += 1
    srms = monotonic / max(1, total)

    return {
        "rdc": float(rdc_r), "rdc_p": float(rdc_p),
        "rdc_ci_lo": rdc_lo, "rdc_ci_hi": rdc_hi,
        "srms": float(srms),
        "crc": float(crc_tau), "crc_p": float(crc_p),
        "crc_ci_lo": crc_lo, "crc_ci_hi": crc_hi,
    }


# ==============================================================================
# Plotting
# ==============================================================================

def plot_per_frame_metrics(per_frame_psnrs, per_frame_ssims, output_dir):
    """Line plot: PSNR and SSIM vs frame index."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = len(per_frame_psnrs)
    frames = list(range(T))
    mean_psnrs = [float(np.mean(v)) if v else 0 for v in per_frame_psnrs]
    std_psnrs = [float(np.std(v)) if v else 0 for v in per_frame_psnrs]
    mean_ssims = [float(np.mean(v)) if v else 0 for v in per_frame_ssims]
    std_ssims = [float(np.std(v)) if v else 0 for v in per_frame_ssims]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(frames, mean_psnrs, "b-o", markersize=5, linewidth=2)
    ax1.fill_between(frames,
                     [m - s for m, s in zip(mean_psnrs, std_psnrs)],
                     [m + s for m, s in zip(mean_psnrs, std_psnrs)],
                     alpha=0.2, color="blue")
    ax1.set_xlabel("Frame Index", fontsize=12)
    ax1.set_ylabel("PSNR (dB)", fontsize=12)
    ax1.set_title("Per-Frame PSNR", fontsize=14)
    ax1.grid(True, alpha=0.3)

    ax2.plot(frames, mean_ssims, "r-o", markersize=5, linewidth=2)
    ax2.fill_between(frames,
                     [m - s for m, s in zip(mean_ssims, std_ssims)],
                     [m + s for m, s in zip(mean_ssims, std_ssims)],
                     alpha=0.2, color="red")
    ax2.set_xlabel("Frame Index", fontsize=12)
    ax2.set_ylabel("SSIM", fontsize=12)
    ax2.set_title("Per-Frame SSIM", fontsize=14)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = Path(output_dir) / "per_frame_metrics.png"
    plt.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_per_rpm_metrics(per_rpm_metrics, output_dir):
    """Bar chart: PSNR / SSIM / LPIPS broken down by RPM."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rpms = sorted(per_rpm_metrics.keys())
    if not rpms:
        return

    psnr_means = [float(np.mean(per_rpm_metrics[r]["psnrs"])) for r in rpms]
    ssim_means = [float(np.mean(per_rpm_metrics[r]["ssims"])) for r in rpms]
    psnr_stds = [float(np.std(per_rpm_metrics[r]["psnrs"])) for r in rpms]
    ssim_stds = [float(np.std(per_rpm_metrics[r]["ssims"])) for r in rpms]

    has_lpips = any(per_rpm_metrics[r]["lpips"] for r in rpms)

    n_metrics = 3 if has_lpips else 2
    fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]

    x = np.arange(len(rpms))
    labels = [str(r) for r in rpms]

    axes[0].bar(x, psnr_means, yerr=psnr_stds, capsize=4, color="steelblue", alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_xlabel("RPM", fontsize=12)
    axes[0].set_ylabel("PSNR (dB)", fontsize=12)
    axes[0].set_title("PSNR by RPM", fontsize=14)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, ssim_means, yerr=ssim_stds, capsize=4, color="indianred", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_xlabel("RPM", fontsize=12)
    axes[1].set_ylabel("SSIM", fontsize=12)
    axes[1].set_title("SSIM by RPM", fontsize=14)
    axes[1].grid(True, axis="y", alpha=0.3)

    if has_lpips:
        lpips_means = [float(np.mean(per_rpm_metrics[r]["lpips"])) if per_rpm_metrics[r]["lpips"] else 0 for r in rpms]
        lpips_stds = [float(np.std(per_rpm_metrics[r]["lpips"])) if per_rpm_metrics[r]["lpips"] else 0 for r in rpms]
        axes[2].bar(x, lpips_means, yerr=lpips_stds, capsize=4, color="mediumpurple", alpha=0.85)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(labels)
        axes[2].set_xlabel("RPM", fontsize=12)
        axes[2].set_ylabel("LPIPS", fontsize=12)
        axes[2].set_title("LPIPS by RPM (lower=better)", fontsize=14)
        axes[2].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = Path(output_dir) / "per_rpm_metrics.png"
    plt.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_metrics_over_epochs(all_results, output_dir):
    """Line plots: metrics vs epoch (for --all_epochs runs)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(all_results) < 2:
        return

    epochs = [r["epoch"] for r in all_results]

    metrics_to_plot = [
        ("psnr_mean", "PSNR (dB)", "steelblue", "higher"),
        ("ssim_mean", "SSIM", "indianred", "higher"),
    ]
    if "lpips_mean" in all_results[0]:
        metrics_to_plot.append(("lpips_mean", "LPIPS", "mediumpurple", "lower"))
    if "fid" in all_results[0] and not np.isnan(all_results[0]["fid"]):
        metrics_to_plot.append(("fid", "FID", "darkgreen", "lower"))
    if "fvd" in all_results[0] and not np.isnan(all_results[0].get("fvd", float("nan"))):
        metrics_to_plot.append(("fvd", "FVD", "darkorange", "lower"))

    n = len(metrics_to_plot)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), squeeze=False)

    for i, (key, label, color, direction) in enumerate(metrics_to_plot):
        ax = axes[i // cols][i % cols]
        vals = [r.get(key, float("nan")) for r in all_results]
        ax.plot(epochs, vals, f"-o", color=color, markersize=5, linewidth=2)
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f"{label} ({direction} is better)", fontsize=13)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].set_visible(False)

    plt.tight_layout()
    path = Path(output_dir) / "metrics_over_epochs.png"
    plt.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


# ==============================================================================
# Tables
# ==============================================================================

def print_results_table(r: dict, title: str = "EVALUATION RESULTS"):
    """Pretty-print a results table to stdout."""
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)
    if "epoch" in r:
        print(f"  Epoch:                 {r['epoch']}")
    print(f"  Clips / pairs:         {r.get('n_clips', r.get('n_pairs', '?'))}")
    print(f"  Frames per video:      {r['num_frames']}")
    print(f"  Resolution:            {r['width']}x{r['height']}")
    print("-" * 72)
    print(f"  {'Metric':<32} {'Value':>12} {'Std':>12}   {'Direction':>8}")
    print("-" * 72)
    print(f"  {'PSNR (dB)':<32} {r['psnr_mean']:>12.2f} {r['psnr_std']:>12.2f}   {'higher':>8}")
    print(f"  {'SSIM':<32} {r['ssim_mean']:>12.4f} {r['ssim_std']:>12.4f}   {'higher':>8}")
    if "lpips_mean" in r:
        print(f"  {'LPIPS':<32} {r['lpips_mean']:>12.4f} {r.get('lpips_std',0):>12.4f}   {'lower':>8}")
    fid_val = r.get("fid", float("nan"))
    fid_str = f"{fid_val:12.2f}" if not np.isnan(fid_val) else f"{'(skipped)':>12}"
    print(f"  {'FID (frame-level)':<32} {fid_str} {'--':>12}   {'lower':>8}")
    fvd_val = r.get("fvd", float("nan"))
    if not np.isnan(fvd_val):
        print(f"  {'FVD proxy':<32} {fvd_val:>12.2f} {'--':>12}   {'lower':>8}")

    # Temporal
    if "gt_temporal_flow_mean" in r:
        print("-" * 72)
        print(f"  {'Temporal Flow (GT)':<32} {r['gt_temporal_flow_mean']:>12.4f} {r.get('gt_temporal_flow_std',0):>12.4f}")
        print(f"  {'Temporal Flow (Gen)':<32} {r['gen_temporal_flow_mean']:>12.4f} {r.get('gen_temporal_flow_std',0):>12.4f}")
        print(f"  {'Temporal Smoothness (GT)':<32} {r['gt_temporal_smoothness']:>12.6f}")
        print(f"  {'Temporal Smoothness (Gen)':<32} {r['gen_temporal_smoothness']:>12.6f}")

    # Physics
    if "rdc" in r:
        print("-" * 72)
        print(f"  {'RDC (RPM-Dynamics Corr.)':<32} {r['rdc']:>12.4f} {'p='+str(round(r['rdc_p'],3)):>12}")
        print(f"  {'SRMS (Roughness Mono.)':<32} {r['srms']:>12.4f} {'[0->1]':>12}")
        print(f"  {'CRC (Cross-RPM Consist.)':<32} {r['crc']:>12.4f} {'p='+str(round(r['crc_p'],3)):>12}")
    print("=" * 72)


def print_per_rpm_table(per_rpm_metrics):
    """Print a per-RPM breakdown table."""
    rpms = sorted(per_rpm_metrics.keys())
    if not rpms:
        return

    has_lpips = any(per_rpm_metrics[r]["lpips"] for r in rpms)

    print("\n" + "=" * 72)
    print("  PER-RPM BREAKDOWN")
    print("=" * 72)
    header = f"  {'RPM':>5}  {'N_frames':>8}  {'PSNR':>10}  {'SSIM':>10}"
    if has_lpips:
        header += f"  {'LPIPS':>10}"
    print(header)
    print("-" * 72)

    for rpm in rpms:
        d = per_rpm_metrics[rpm]
        n = len(d["psnrs"])
        psnr_str = f"{np.mean(d['psnrs']):10.2f}" if d["psnrs"] else f"{'--':>10}"
        ssim_str = f"{np.mean(d['ssims']):10.4f}" if d["ssims"] else f"{'--':>10}"
        line = f"  {rpm:>5}  {n:>8}  {psnr_str}  {ssim_str}"
        if has_lpips:
            lp_str = f"{np.mean(d['lpips']):10.4f}" if d["lpips"] else f"{'--':>10}"
            line += f"  {lp_str}"
        print(line)

    # Overall
    all_p = [v for r in rpms for v in per_rpm_metrics[r]["psnrs"]]
    all_s = [v for r in rpms for v in per_rpm_metrics[r]["ssims"]]
    all_l = [v for r in rpms for v in per_rpm_metrics[r]["lpips"]]
    total_n = len(all_p)
    overall = f"  {'ALL':>5}  {total_n:>8}  {np.mean(all_p):10.2f}  {np.mean(all_s):10.4f}"
    if has_lpips and all_l:
        overall += f"  {np.mean(all_l):10.4f}"
    print("-" * 72)
    print(overall)
    print("=" * 72)


def save_results_csv(results, per_rpm_metrics, output_dir):
    """Save both aggregate and per-RPM results to CSV."""
    out_dir = Path(output_dir)

    # Aggregate
    agg_path = out_dir / "results.csv"
    pd.DataFrame([results]).to_csv(agg_path, index=False)
    print(f"  Saved {agg_path}")

    # Per-RPM
    if per_rpm_metrics:
        rows = []
        for rpm in sorted(per_rpm_metrics.keys()):
            d = per_rpm_metrics[rpm]
            row = {
                "rpm": rpm,
                "n_frames": len(d["psnrs"]),
                "psnr_mean": float(np.mean(d["psnrs"])) if d["psnrs"] else None,
                "psnr_std": float(np.std(d["psnrs"])) if d["psnrs"] else None,
                "ssim_mean": float(np.mean(d["ssims"])) if d["ssims"] else None,
                "ssim_std": float(np.std(d["ssims"])) if d["ssims"] else None,
            }
            if d["lpips"]:
                row["lpips_mean"] = float(np.mean(d["lpips"]))
                row["lpips_std"] = float(np.std(d["lpips"]))
            rows.append(row)
        rpm_path = out_dir / "per_rpm_results.csv"
        pd.DataFrame(rows).to_csv(rpm_path, index=False)
        print(f"  Saved {rpm_path}")


# ==============================================================================
# Pre-generated evaluation (legacy mode)
# ==============================================================================

def evaluate_epoch_pregenerated(epoch, gen_dir, metadata_csv, rpms, num_clips,
                                num_frames, width, height, crop_width, crop_height,
                                skip_fid):
    """Evaluate pre-generated sample videos (legacy mode)."""
    print(f"\n  Mode: PRE-GENERATED (comparing sample videos)")
    print(f"  Loading generated videos (epoch {epoch}) ...")
    gen_by_rpm = collect_gen_videos(gen_dir, epoch, rpms, num_frames, width, height)
    if not gen_by_rpm:
        print(f"  No generated videos found for epoch {epoch}, skipping.")
        return {}

    avail_rpms = sorted(gen_by_rpm.keys())

    print(f"  Loading GT clips ({num_clips} per RPM, center-crop {crop_width}x{crop_height}) ...")
    gt_by_rpm = collect_gt_clips(metadata_csv, avail_rpms, num_clips, num_frames, width, height,
                                 crop_width=crop_width, crop_height=crop_height)

    gt_list, gen_list, gen_rpm_map = [], [], {}
    for rpm in avail_rpms:
        gt_clips = gt_by_rpm.get(rpm, [])
        if not gt_clips:
            continue
        gen_vid = gen_by_rpm[rpm]
        for clip in gt_clips:
            gt_list.append(clip)
            gen_list.append(gen_vid)
        gen_rpm_map[rpm] = gen_vid

    if not gt_list:
        print("  No matching GT clips found, skipping.")
        return {}

    gt_arr = np.stack(gt_list, axis=0)
    gen_arr = np.stack(gen_list, axis=0)

    results = {"epoch": epoch, "n_pairs": len(gt_list), "n_clips": len(gt_list),
               "num_frames": num_frames, "width": width, "height": height}

    print("  Computing PSNR / SSIM ...")
    results.update(compute_psnr_ssim(gt_arr, gen_arr))

    print("  Computing LPIPS ...")
    results.update(compute_lpips(gt_arr, gen_arr))

    if not skip_fid:
        print("  Computing FID (frame-level) ...")
        results["fid"] = compute_fid(gt_arr, gen_arr)
    else:
        results["fid"] = float("nan")

    print("  Computing FVD proxy ...")
    fvd_val, fvd_lo, fvd_hi = compute_fvd_i3d(gt_arr, gen_arr, return_ci=True)
    results["fvd"] = fvd_val
    results["fvd_ci_lo"] = fvd_lo
    results["fvd_ci_hi"] = fvd_hi

    print("  Computing temporal metrics ...")
    gt_temporal = compute_temporal_metrics(gt_arr)
    gen_temporal = compute_temporal_metrics(gen_arr)
    for k, v in gt_temporal.items():
        results[f"gt_{k}"] = v
    for k, v in gen_temporal.items():
        results[f"gen_{k}"] = v

    print("  Computing physics metrics ...")
    results.update(compute_physics_metrics(gen_rpm_map))

    return results


# ==============================================================================
# CLI
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate PhysDiff-Polish generated videos.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Model-based (matches validate_epoch, recommended):
  python scripts/eval_videos.py --checkpoint checkpoints/final

  # Pre-generated sample comparison:
  python scripts/eval_videos.py --epoch 50

  # All epochs, save to CSV + plots:
  python scripts/eval_videos.py --all_epochs --output_dir eval_results
""",
    )
    # Mode selection
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Checkpoint dir for model-based eval (replicates validate_epoch)")
    p.add_argument("--pretrained_model", type=Path,
                   default=REPO / "models" / "stable-video-diffusion-img2vid-xt",
                   help="Path to base SVD-xt model")

    # Data / generation
    p.add_argument("--gen_dir", type=Path,
                   default=REPO / "checkpoints" / "samples",
                   help="Dir with pre-generated epoch*.mp4 (legacy mode)")
    p.add_argument("--metadata_csv", type=Path,
                   default=REPO / "data" / "metadata.csv")
    p.add_argument("--epoch", type=int, default=None,
                   help="Epoch to evaluate (legacy mode, default: latest)")
    p.add_argument("--all_epochs", action="store_true",
                   help="Evaluate every epoch (legacy mode)")
    p.add_argument("--rpms", type=str, default="10,20,30,40",
                   help="Comma-separated RPMs (legacy mode)")
    p.add_argument("--num_clips", type=parse_num_clips_arg, default=10,
                   help="Number of test clips to evaluate, or 'all'")
    p.add_argument("--cfg_scale", type=float, default=3.0,
                   help="CFG scale for model-based generation")

    # Resolution
    p.add_argument("--num_frames", type=int, default=30)
    p.add_argument("--width", type=int, default=0,
                   help="Output width; <=0 means auto infer from dataset preprocessing")
    p.add_argument("--height", type=int, default=0,
                   help="Output height; <=0 means auto infer from dataset preprocessing")
    p.add_argument("--crop_width", type=int, default=736)
    p.add_argument("--crop_height", type=int, default=184)
    p.add_argument("--resize_factor", type=float, default=0.25)

    # Output
    p.add_argument("--output_dir", type=Path, default=REPO / "eval_results",
                   help="Directory for all outputs (plots, CSVs, images)")
    p.add_argument("--skip_fid", action="store_true")
    p.add_argument("--save_csv", type=Path, default=None,
                   help="(legacy) Save results table to this CSV")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ═══════════════════════════════════════════════════════════════════════
    # MODE A: Model-based evaluation (recommended)
    # ═══════════════════════════════════════════════════════════════════════
    if args.checkpoint is not None:
        results, per_frame_psnrs, per_frame_ssims, per_rpm_metrics = model_based_eval(
            checkpoint_dir=args.checkpoint,
            pretrained_model=args.pretrained_model,
            metadata_csv=args.metadata_csv,
            num_clips=args.num_clips,
            num_frames=args.num_frames,
            output_width=args.width,
            output_height=args.height,
            crop_width=args.crop_width,
            crop_height=args.crop_height,
            resize_factor=args.resize_factor,
            cfg_scale=args.cfg_scale,
            output_dir=out_dir,
            skip_fid=args.skip_fid,
        )

        # Print tables
        ckpt_name = args.checkpoint.name
        print_results_table(results, title=f"MODEL-BASED EVAL: {ckpt_name}")
        print_per_rpm_table(per_rpm_metrics)

        # Save CSV
        save_results_csv(results, per_rpm_metrics, out_dir)

        # Plots
        print("\n  Generating plots ...")
        plot_per_frame_metrics(per_frame_psnrs, per_frame_ssims, out_dir)
        plot_per_rpm_metrics(per_rpm_metrics, out_dir)

        print(f"\n  All outputs saved to: {out_dir}/")
        return

    # ═══════════════════════════════════════════════════════════════════════
    # MODE B: Pre-generated sample comparison (legacy)
    # ═══════════════════════════════════════════════════════════════════════
    rpms = [int(r) for r in args.rpms.split(",")]

    if args.all_epochs:
        mp4s = sorted(args.gen_dir.glob("epoch*_rpm*.mp4"))
        epochs = sorted({int(f.stem.split("_rpm")[0].replace("epoch", "")) for f in mp4s})
        if not epochs:
            print(f"No generated videos found in {args.gen_dir}")
            sys.exit(1)
    else:
        if args.epoch is not None:
            epochs = [args.epoch]
        else:
            candidates = set.intersection(*[
                {int(f.stem.split("_rpm")[0].replace("epoch", ""))
                 for f in args.gen_dir.glob(f"epoch*_rpm{rpm}.mp4")}
                for rpm in rpms
            ])
            if not candidates:
                print(f"No generated videos found in {args.gen_dir} for RPMs {rpms}")
                sys.exit(1)
            epochs = [max(candidates)]
            print(f"Auto-selected epoch {epochs[0]}")

    all_results = []
    for epoch in epochs:
        print(f"\n{'─'*65}")
        print(f"  Evaluating epoch {epoch} ...")
        r = evaluate_epoch_pregenerated(epoch, args.gen_dir, args.metadata_csv,
                                        rpms, args.num_clips, args.num_frames,
                                        args.width, args.height,
                                        args.crop_width, args.crop_height, args.skip_fid)
        if r:
            print_results_table(r, title=f"EPOCH {epoch}: Pre-Generated vs GT")
            all_results.append(r)

    # Save CSV
    if all_results:
        csv_path = args.save_csv or (out_dir / "all_epochs_results.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_results).to_csv(csv_path, index=False)
        print(f"\n  Results saved to {csv_path}")

    # Epoch-over-epoch plots
    if len(all_results) > 1:
        print("\n  Generating epoch-over-epoch plots ...")
        plot_metrics_over_epochs(all_results, out_dir)

    print(f"\n  All outputs saved to: {out_dir}/")


if __name__ == "__main__":
    main()
