#!/usr/bin/env python3
"""Perceptual evaluation on the test split (PSNR / SSIM / LPIPS / FID / FVD).

Per requested contract: 5 seeds, mean ± std for every metric. The
generation step is re-seeded per clip; the diffusion checkpoint is loaded once
for this CLI process. Heavy torchvision nets used only during metrics are freed
after each metric block (see ``compute_perceptual_metrics``) so VRAM does not
accumulate across seeds — without moving the whole diffusion pipeline to CPU,
which would force huge slow weight copies each seed.

Outputs
-------
    <output_dir>/seed_<k>/per_clip.csv      one row per evaluated clip
    <output_dir>/seed_<k>/summary.json      flat metrics dict
    <output_dir>/multiseed_summary.json     mean/std across seeds

Usage
-----
    python -m scripts.eval.cli.eval_perceptual \\
        --model_dir   checkpoints/synthetic_q4_A1_both \\
        --suite       synthetic \\
        --output_dir  eval/synthetic_q4_A1_both/synthetic/perceptual \\
        --seeds       0,1,2,3,4
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from dataclasses import replace

from scripts.eval.suites import get_suite  # noqa: E402
from scripts.eval.generate import (  # noqa: E402
    load_model, generate_video, load_test_dataset, save_mp4,
)
from scripts.eval.metrics import compute_perceptual_metrics  # noqa: E402
from scripts.eval.aggregate import write_multiseed_summary  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True, type=Path,
                   help="Directory containing the model 'final/' subfolder")
    p.add_argument("--checkpoint_subdir", default="final",
                   help="Subdirectory under --model_dir holding the checkpoint")
    p.add_argument("--suite", required=True, choices=["real", "synthetic"])
    p.add_argument("--metadata_csv", type=Path, default=None,
                   help="Override test metadata (required for LOSO folds: "
                   "experiment_suites/.../holdout_XX/test.csv)")
    p.add_argument("--output_dir", required=True, type=Path)
    p.add_argument("--seeds", default="0,1,2,3,4",
                   help="Comma-separated list of seeds to run")
    p.add_argument("--num_clips", default="all",
                   help="Number of test clips to evaluate ('all' or int)")
    p.add_argument("--num_frames", type=int, default=None,
                   help="Override suite default")
    p.add_argument("--frame_stride", type=int, default=None,
                   help="Temporal stride when loading GT frames (e.g. 10 for longT models)")
    p.add_argument("--cfg_scale", type=float, default=None)
    p.add_argument("--save_videos", action="store_true",
                   help="Persist generated MP4s (large)")
    p.add_argument("--skip_fid", action="store_true")
    return p.parse_args()


def _select_indices(test_dataset, num_clips: str) -> list[int]:
    n = len(test_dataset)
    if num_clips == "all":
        return list(range(n))
    k = int(num_clips)
    if k >= n:
        return list(range(n))
    step = n / float(k)
    return [int(round(i * step)) for i in range(k)]


def run_one_seed(args, suite, model, test_dataset, indices, seed: int,
                 seed_dir: Path) -> dict:
    seed_dir.mkdir(parents=True, exist_ok=True)
    print(f"[perceptual] seed={seed}  clips={len(indices)}")

    num_frames = args.num_frames or suite.num_frames
    cfg_scale = args.cfg_scale if args.cfg_scale is not None else suite.cfg_scale

    gt_videos: list[np.ndarray] = []
    gen_videos: list[np.ndarray] = []
    rows = []

    for ci, idx in enumerate(indices):
        sample = test_dataset[idx]
        cond_image = sample["cond_image"]
        physics_params = sample["physics_params"]

        gt_frames = (sample["video"].permute(0, 2, 3, 1).cpu().numpy() * 255
                    ).clip(0, 255).astype(np.uint8)
        gt_frames = gt_frames[:num_frames]

        gen_frames = generate_video(
            model, cond_image, physics_params,
            num_frames=num_frames, cfg_scale=cfg_scale,
            seed=int(seed) * 1_000_003 + idx,
        )
        gen_frames = gen_frames[:num_frames]
        n_t = min(gt_frames.shape[0], gen_frames.shape[0])
        gt_videos.append(gt_frames[:n_t])
        gen_videos.append(gen_frames[:n_t])

        if args.save_videos:
            save_mp4(gen_frames, seed_dir / "videos" / f"clip{idx}.mp4",
                     fps=suite.fps)

        rows.append({"clip_idx": int(idx),
                     "n_frames_gt": int(gt_frames.shape[0]),
                     "n_frames_gen": int(gen_frames.shape[0]),
                     "rpm": float(sample.get("rpm", float("nan"))),
                     "surface": str(sample.get("surface_type", ""))})
        if (ci + 1) % 10 == 0:
            print(f"[perceptual]   generated {ci + 1}/{len(indices)}")

    gt_arr = np.stack(gt_videos, axis=0)
    gen_arr = np.stack(gen_videos, axis=0)

    print("[perceptual]   computing metrics (PSNR/SSIM/LPIPS/FID/FVD) …",
          flush=True)
    metrics = compute_perceptual_metrics(gt_arr, gen_arr,
                                         skip_fid=args.skip_fid)
    gc.collect()

    pd.DataFrame(rows).to_csv(seed_dir / "per_clip.csv", index=False)
    summary = {"seed": int(seed), "n_clips": int(len(indices)), **metrics}
    with open(seed_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    args = parse_args()
    suite = get_suite(args.suite)
    if args.metadata_csv is not None:
        suite = replace(suite, metadata_csv=args.metadata_csv.resolve())
    if args.frame_stride is not None:
        suite = replace(suite, frame_stride=args.frame_stride)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    print(f"[perceptual] suite={args.suite}  metadata_csv={suite.metadata_csv}  "
          f"model_dir={args.model_dir}  seeds={seeds}")

    test_dataset = load_test_dataset(suite)
    indices = _select_indices(test_dataset, args.num_clips)

    ckpt_dir = args.model_dir / args.checkpoint_subdir
    if not ckpt_dir.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_dir}")
    model = load_model(ckpt_dir, suite)

    for seed in seeds:
        seed_dir = args.output_dir / f"seed_{seed}"
        run_one_seed(args, suite, model, test_dataset, indices, seed, seed_dir)

    write_multiseed_summary(args.output_dir)
    print(f"[perceptual] DONE  → {args.output_dir}")


if __name__ == "__main__":
    main()
