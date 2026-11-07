#!/usr/bin/env python3
"""One-shot evaluation driver.

Runs perceptual + slip_test + slip_sweep stages for a given model on a
given suite, then writes a top-level ``model_summary.json`` linking the
three multiseed summaries.

LOSO checkpoints (folder names containing ``loso_holdout{10|20|30|40}``)
automatically evaluate on that fold's ``test.csv`` — **every clip is at
the held-out RPM** (true leave-one-speed-out test).

Usage
-----
    # Auto suite + LOSO metadata from folder name
    python -u -m scripts.eval.cli.eval_model \\
        --model_dir   final_trained_models/A1_loso_holdout10_100_strat_s42_gpu0 \\
        --auto_profile \\
        --output_root eval/ \\
        --seeds       0,1,2,3,4

    # Explicit
    python -u -m scripts.eval.cli.eval_model \\
        --model_dir   final_trained_models/synthetic_q4_A1_both \\
        --suite       synthetic \\
        --output_root eval/ \\
        --seeds       0,1,2,3,4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.eval.profile import describe_profile, infer_metadata_csv  # noqa: E402
from scripts.eval.profile import infer_suite_kind, infer_frame_stride  # noqa: E402


_STAGE_TO_MODULE = {
    "perceptual": "scripts.eval.cli.eval_perceptual",
    "slip_test":  "scripts.eval.cli.eval_slip_test",
    "slip_sweep": "scripts.eval.cli.eval_slip_sweep",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True, type=Path)
    p.add_argument("--checkpoint_subdir", default="final")
    p.add_argument("--suite", choices=["real", "synthetic"], default=None,
                   help="Required unless --auto_profile")
    p.add_argument("--metadata_csv", type=Path, default=None,
                   help="Override test CSV (auto-set for LOSO when "
                   "--auto_profile)")
    p.add_argument("--auto_profile", action="store_true",
                   help="Infer --suite from folder name (synthetic_q4_* vs real) "
                   "and LOSO fold test.csv when applicable")
    p.add_argument("--output_root", required=True, type=Path)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--stages", default="perceptual,slip_test,slip_sweep",
                   help="Comma-separated subset of perceptual,slip_test,slip_sweep")
    p.add_argument("--num_frames", type=int, default=None)
    p.add_argument("--frame_stride", type=int, default=None,
                   help="Temporal stride for GT frame loading; "
                   "auto-set to 10 for longT models when --auto_profile")
    p.add_argument("--cfg_scale", type=float, default=None)
    p.add_argument("--save_videos", action="store_true")
    p.add_argument("--save_per_track", action="store_true")
    p.add_argument("--save_track_points", action="store_true",
                   help="Forward to slip stages for post-hoc gate sweeps")
    p.add_argument("--skip_fid", action="store_true")
    p.add_argument("--num_clips", default="all")
    p.add_argument("--python_bin", default=sys.executable)
    return p.parse_args()


def _run_stage(stage: str, args, model_id: str, *,
               suite: str, metadata_csv: Path | None) -> Path:
    out_dir = args.output_root / model_id / suite / stage
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        args.python_bin, "-u", "-m", _STAGE_TO_MODULE[stage],
        "--model_dir", str(args.model_dir.resolve()),
        "--checkpoint_subdir", args.checkpoint_subdir,
        "--suite", suite,
        "--output_dir", str(out_dir),
        "--seeds", args.seeds,
    ]
    if metadata_csv is not None:
        cmd += ["--metadata_csv", str(metadata_csv.resolve())]

    if args.num_frames is not None:
        cmd += ["--num_frames", str(args.num_frames)]
    if args.frame_stride is not None:
        cmd += ["--frame_stride", str(args.frame_stride)]
    if args.cfg_scale is not None:
        cmd += ["--cfg_scale", str(args.cfg_scale)]
    if stage == "perceptual":
        cmd += ["--num_clips", args.num_clips]
        if args.skip_fid:
            cmd.append("--skip_fid")
        if args.save_videos:
            cmd.append("--save_videos")
    elif stage == "slip_test":
        cmd += ["--num_clips", args.num_clips]
        if args.save_per_track:
            cmd.append("--save_per_track")
        if args.save_track_points:
            cmd.append("--save_track_points")
        if args.save_videos:
            cmd.append("--save_videos")
    elif stage == "slip_sweep":
        if args.save_per_track:
            cmd.append("--save_per_track")
        if args.save_track_points:
            cmd.append("--save_track_points")
        if args.save_videos:
            cmd.append("--save_videos")

    print(f"[eval_model] launching stage={stage}: {' '.join(cmd)}")
    completed = subprocess.run(cmd, cwd=str(REPO))
    if completed.returncode != 0:
        raise SystemExit(f"[eval_model] stage {stage} failed "
                         f"(exit={completed.returncode})")
    return out_dir


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    if args.auto_profile:
        suite = infer_suite_kind(args.model_dir)
        meta = infer_metadata_csv(args.model_dir)
        if args.metadata_csv is not None:
            meta = args.metadata_csv.resolve()
        elif meta is None:
            meta = None
        args.suite = suite
        args.metadata_csv = meta
        if args.frame_stride is None:
            args.frame_stride = infer_frame_stride(args.model_dir)
            if args.frame_stride == 1:
                args.frame_stride = None  # don't pass default; keep CLI clean
    elif args.suite is None:
        raise SystemExit("Provide --suite real|synthetic or --auto_profile")

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in stages:
        if s not in _STAGE_TO_MODULE:
            raise SystemExit(f"Unknown stage '{s}'. "
                             f"Known: {sorted(_STAGE_TO_MODULE)}")

    model_id = args.model_dir.name
    profile = describe_profile(args.model_dir)
    if args.metadata_csv is not None:
        profile["metadata_csv_effective"] = str(Path(args.metadata_csv).resolve())

    print(f"[eval_model] model_id={model_id}  suite={args.suite}  "
          f"metadata_csv={profile.get('metadata_csv_effective', profile['metadata_csv'])}  "
          f"stages={stages}")

    summary = {
        "model_id": model_id,
        "suite": args.suite,
        "profile": profile,
        "stages": {},
        "model_dir": str(args.model_dir.resolve()),
    }

    meta_csv = Path(args.metadata_csv).resolve() if args.metadata_csv else None

    for stage in stages:
        out_dir = _run_stage(stage, args, model_id,
                             suite=args.suite, metadata_csv=meta_csv)
        ms_summary = out_dir / "multiseed_summary.json"
        summary["stages"][stage] = {
            "output_dir": str(out_dir),
            "multiseed_summary": str(ms_summary)
                if ms_summary.exists() else None,
        }

    top_summary = args.output_root / model_id / args.suite / "model_summary.json"
    top_summary.parent.mkdir(parents=True, exist_ok=True)
    with open(top_summary, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval_model] DONE → {top_summary}")


if __name__ == "__main__":
    main()
