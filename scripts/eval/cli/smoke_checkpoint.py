#!/usr/bin/env python3
"""Minimal checkpoint probe: load weights + generate one short clip.

Use before launching multi-hour eval batches (A2 film conditioning,
missing rpm_film.pt, concat vs disentangled mismatch, etc.).

Examples
--------
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.eval.cli.smoke_checkpoint \\
        --model_dir final_trained_models/A2_film --auto_profile

    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.eval.cli.smoke_checkpoint \\
        --model_dir final_trained_models/A5_eff_bs2 \\
        --suite real --metadata_csv data/test.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from dataclasses import replace

from scripts.eval.generate import load_model, load_test_dataset, generate_video  # noqa: E402
from scripts.eval.profile import infer_metadata_csv, infer_suite_kind  # noqa: E402
from scripts.eval.suites import get_suite  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True, type=Path)
    p.add_argument("--checkpoint_subdir", default="final")
    p.add_argument("--suite", choices=["real", "synthetic"], default=None)
    p.add_argument("--metadata_csv", type=Path, default=None)
    p.add_argument("--auto_profile", action="store_true")
    p.add_argument("--num_frames", type=int, default=8)
    p.add_argument("--cfg_scale", type=float, default=None)
    p.add_argument("--clip_idx", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.auto_profile:
        suite_name = infer_suite_kind(args.model_dir)
        meta = infer_metadata_csv(args.model_dir)
        if args.metadata_csv is not None:
            meta = args.metadata_csv.resolve()
        args.suite = suite_name
        args.metadata_csv = meta
    elif args.suite is None:
        raise SystemExit("Provide --suite or --auto_profile")

    suite = get_suite(args.suite)
    if args.metadata_csv is not None:
        suite = replace(suite, metadata_csv=args.metadata_csv.resolve())

    ckpt = args.model_dir.resolve() / args.checkpoint_subdir
    if not ckpt.exists():
        raise SystemExit(f"Missing checkpoint dir: {ckpt}")

    print(f"[smoke] suite={args.suite}  metadata={suite.metadata_csv}")
    print(f"[smoke] loading {ckpt} …")
    model = load_model(ckpt, suite)

    ds = load_test_dataset(suite)
    if args.clip_idx >= len(ds):
        raise SystemExit(f"clip_idx {args.clip_idx} >= len(dataset) {len(ds)}")
    sample = ds[args.clip_idx]
    cfg_sc = args.cfg_scale if args.cfg_scale is not None else suite.cfg_scale

    print(f"[smoke] generating {args.num_frames} frames (cfg_scale={cfg_sc}) …")
    with torch.no_grad():
        vid = generate_video(
            model,
            sample["cond_image"],
            sample["physics_params"],
            num_frames=args.num_frames,
            cfg_scale=cfg_sc,
            seed=0,
        )
    print(f"[smoke] OK  shape={vid.shape}  dtype={vid.dtype}  "
          f"conditioning_mode={model.conditioning_mode}")


if __name__ == "__main__":
    main()
