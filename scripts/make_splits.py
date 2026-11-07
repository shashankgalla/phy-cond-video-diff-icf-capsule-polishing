#!/usr/bin/env python3
"""
make_splits.py — Create train / val / test splits with speed holdout support.

Split policies (--split_mode):
  temporal (default): Within each source video, split by contiguous temporal
      blocks to avoid near-duplicate frame leakage across splits. The first
      train_frac of the timeline goes to train, next val_frac to val, last
      test_frac to test. This is the recommended mode for NeurIPS.
  random: Original random shuffle within each (rpm, surface_type) group.
      Used in the CVPR workshop submission. Kept for backward compatibility.

Default holdout policy:
- Hold out all clips at RPM=30 into test set (unseen-speed test)
- Split remaining clips as 70/10/20 (train/val/test)

Outputs (next to metadata.csv):
  data/train.csv
  data/val.csv
  data/test.csv
  data/splits_summary.txt
"""

import argparse
import random
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata_csv", type=Path, default=REPO / "data" / "metadata.csv")
    p.add_argument("--holdout_rpm", type=str, default="30.0",
                   help="RPM to hold out entirely into test set. Pass 'none' to mix all speeds.")
    p.add_argument("--train", type=float, default=0.70, help="Train fraction on non-holdout clips")
    p.add_argument("--val", type=float, default=0.10, help="Val fraction on non-holdout clips")
    p.add_argument("--test", type=float, default=0.20, help="Test fraction on non-holdout clips")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split_mode", choices=["temporal", "random"], default="temporal",
                   help="'temporal' splits by contiguous time blocks (no leakage); "
                        "'random' shuffles clips (original CVPR workshop behavior).")
    p.add_argument("--force", action="store_true", help="Overwrite existing split CSV files")
    return p.parse_args()


def split_temporal(df, train_frac, val_frac, test_frac):
    """Split by contiguous temporal blocks within each source video.

    Clips are sorted by start_frame within each source_video group, then
    assigned to train/val/test by temporal position.  A buffer zone at each
    split boundary drops clips whose frames would overlap with the adjacent
    split, eliminating near-duplicate frame leakage.
    """
    train_rows, val_rows, test_rows = [], [], []

    for source_video, group in df.groupby("source_video"):
        group_sorted = group.sort_values("start_frame")
        indices = group_sorted.index.tolist()
        start_frames = group_sorted["start_frame"].values
        end_frames = group_sorted["end_frame"].values
        clip_len = int(end_frames[0] - start_frames[0])  # e.g. 30

        n = len(indices)
        n_train = max(1, round(n * train_frac))
        n_val = max(1, round(n * val_frac))

        # Determine boundary frames
        train_end_frame = end_frames[n_train - 1]
        val_start_idx = n_train
        val_end_idx = n_train + n_val

        # Drop clips in the buffer zone at train/val boundary:
        # any clip whose frames overlap with train's last clip
        while val_start_idx < len(indices) and start_frames[val_start_idx] < train_end_frame:
            val_start_idx += 1

        # Recompute val end
        actual_n_val = max(1, round((len(indices) - val_start_idx) * val_frac / (val_frac + test_frac)))
        val_end_idx = val_start_idx + actual_n_val

        # Drop clips in the buffer zone at val/test boundary
        if val_end_idx < len(indices):
            val_end_frame = end_frames[min(val_end_idx - 1, len(indices) - 1)]
            test_start_idx = val_end_idx
            while test_start_idx < len(indices) and start_frames[test_start_idx] < val_end_frame:
                test_start_idx += 1
        else:
            test_start_idx = len(indices)

        train_rows.extend(indices[:n_train])
        val_rows.extend(indices[val_start_idx:val_end_idx])
        test_rows.extend(indices[test_start_idx:])

    return (
        df.loc[train_rows].reset_index(drop=True),
        df.loc[val_rows].reset_index(drop=True),
        df.loc[test_rows].reset_index(drop=True),
    )


def split_random(df_non_holdout, train_frac, val_frac, test_frac, seed):
    """Original random shuffle split (CVPR workshop behavior)."""
    rng = random.Random(seed)
    train_rows, val_rows, test_rows = [], [], []

    for (_, _), group in df_non_holdout.groupby(["rpm", "surface_type"]):
        indices = group.index.tolist()
        rng.shuffle(indices)
        n = len(indices)

        n_train = max(1, round(n * train_frac))
        n_val = max(1, round(n * val_frac))
        n_test = n - n_train - n_val

        if n_test < 1:
            n_test = 1
            if n_train > n_val and n_train > 1:
                n_train -= 1
            elif n_val > 1:
                n_val -= 1

        # If rounding overshoots, trim train first.
        while n_train + n_val + n_test > n and n_train > 1:
            n_train -= 1
        while n_train + n_val + n_test > n and n_val > 1:
            n_val -= 1

        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:n_train + n_val + n_test]

        train_rows.extend(train_idx)
        val_rows.extend(val_idx)
        test_rows.extend(test_idx)

    return (
        df_non_holdout.loc[train_rows].reset_index(drop=True),
        df_non_holdout.loc[val_rows].reset_index(drop=True),
        df_non_holdout.loc[test_rows].reset_index(drop=True),
    )


def main():
    args = parse_args()
    total = args.train + args.val + args.test
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train + val + test must sum to 1.0")

    df = pd.read_csv(args.metadata_csv)
    out_dir = args.metadata_csv.parent
    train_path = out_dir / "train.csv"
    val_path = out_dir / "val.csv"
    test_path = out_dir / "test.csv"

    existing = [p for p in [train_path, val_path, test_path] if p.exists()]
    if existing and not args.force:
        paths = ", ".join(str(p.name) for p in existing)
        print(f"[warn] Existing split files found: {paths}")
        print("       Use --force to overwrite.")
        return

    if args.holdout_rpm.strip().lower() == "none":
        holdout_df = df.iloc[:0].copy()  # empty
        non_holdout_df = df.copy().reset_index(drop=True)
        print("[info] No speed holdout — all data mixed into stratified split.")
    else:
        holdout_rpm_val = float(args.holdout_rpm)
        holdout_mask = (df["rpm"].astype(float) == holdout_rpm_val)
        holdout_df = df[holdout_mask].copy().reset_index(drop=True)
        non_holdout_df = df[~holdout_mask].copy().reset_index(drop=True)
        if len(holdout_df) == 0:
            print(f"[warn] No rows found for holdout_rpm={holdout_rpm_val}. Test set will use non-holdout split only.")
        args.holdout_rpm = holdout_rpm_val  # normalize for summary printing

    if args.split_mode == "temporal":
        train_df, val_df, non_holdout_test_df = split_temporal(
            non_holdout_df,
            train_frac=args.train,
            val_frac=args.val,
            test_frac=args.test,
        )
    else:
        train_df, val_df, non_holdout_test_df = split_random(
            non_holdout_df,
            train_frac=args.train,
            val_frac=args.val,
            test_frac=args.test,
            seed=args.seed,
        )

    test_df = pd.concat([non_holdout_test_df, holdout_df], ignore_index=True)

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    lines = []
    lines.append("=" * 70)
    lines.append(f"  Dataset splits (mode={args.split_mode})")
    lines.append("=" * 70)
    lines.append(f"  Total clips                    : {len(df)}")
    lines.append(f"  Holdout RPM (all -> test)      : {args.holdout_rpm}")
    lines.append(f"  Holdout clips in test          : {len(holdout_df)}")
    lines.append(f"  Non-holdout split ratio        : train={args.train:.2f}, val={args.val:.2f}, test={args.test:.2f}")
    lines.append(f"  Train clips                    : {len(train_df)}")
    lines.append(f"  Val clips                      : {len(val_df)}")
    lines.append(f"  Test clips (including holdout) : {len(test_df)}")
    lines.append("-" * 70)
    lines.append(f"  {'RPM':>7} {'Surface':>12} {'Train':>8} {'Val':>8} {'Test':>8}")
    lines.append(f"  {'---':>7} {'-------':>12} {'-----':>8} {'---':>8} {'----':>8}")

    all_keys = sorted(df[["rpm", "surface_type"]].drop_duplicates().itertuples(index=False), key=lambda x: (x[0], x[1]))
    for rpm, surf in all_keys:
        tr = len(train_df[(train_df.rpm == rpm) & (train_df.surface_type == surf)])
        vl = len(val_df[(val_df.rpm == rpm) & (val_df.surface_type == surf)])
        te = len(test_df[(test_df.rpm == rpm) & (test_df.surface_type == surf)])
        lines.append(f"  {str(int(rpm)):>7} {str(surf):>12} {tr:>8} {vl:>8} {te:>8}")

    lines.append("=" * 70)
    summary = "\n".join(lines)
    print(summary)
    (out_dir / "splits_summary.txt").write_text(summary + "\n")
    print(f"\nFiles written to {out_dir}/")


if __name__ == "__main__":
    main()
