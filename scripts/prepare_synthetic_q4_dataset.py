#!/usr/bin/env python3
"""Prepare a 1/4-size controlled C-slip training dataset.

Input is the already-cropped Blender dataset:

    data_synthetic_preprocessed/controlled_c_slip/<sim_id>/frames/frame_*.png

Output is a model-ready copy with frames resized to 480x48 by default, plus
deterministic split CSVs:

    data_synthetic_q4/metadata.csv
    data_synthetic_q4/train.csv   # 400 clips
    data_synthetic_q4/val.csv     # 40 clips
    data_synthetic_q4/test.csv    # 100 clips

The split is temporal within every rendered sequence: 20 train windows, 2 val
windows, and 5 test windows per sequence. 800 frames cannot hold 27 strictly
non-overlapping 30-frame windows, so the 27th is a tail window at frame 770;
its overlap stays inside the test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import pandas as pd


REPO = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input_root",
        type=Path,
        default=REPO / "data_synthetic_preprocessed",
    )
    p.add_argument("--group", default="controlled_c_slip")
    p.add_argument(
        "--output_root",
        type=Path,
        default=REPO / "data_synthetic_q4",
    )
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=48)
    p.add_argument("--clip_length", type=int, default=30)
    p.add_argument("--train_per_sim", type=int, default=20)
    p.add_argument("--val_per_sim", type=int, default=2)
    p.add_argument("--test_per_sim", type=int, default=5)
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def natural_key(path: Path):
    try:
        return int(path.name.split("_")[1])
    except Exception:
        return path.name


def read_metadata(meta_path: Path) -> dict:
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata: {meta_path}")
    return json.loads(meta_path.read_text())


def find_frames(frames_dir: Path) -> list[Path]:
    frames = sorted(frames_dir.glob("frame_*.png"))
    if not frames:
        raise FileNotFoundError(f"No frame_*.png files under {frames_dir}")
    return frames


def resize_sequence(src_seq: Path, dst_seq: Path, width: int, height: int,
                    force: bool, skip_existing: bool) -> int:
    src_frames = find_frames(src_seq / "frames")
    dst_frames = dst_seq / "frames"
    dst_frames.mkdir(parents=True, exist_ok=True)

    done_marker = dst_seq / ".q4_complete"
    if skip_existing and done_marker.exists():
        return len(src_frames)

    if force and dst_frames.exists():
        for p in dst_frames.glob("frame_*.png"):
            p.unlink()

    for src in src_frames:
        dst = dst_frames / src.name
        if skip_existing and dst.exists():
            continue
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read {src}")
        small = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        ok = cv2.imwrite(str(dst), small)
        if not ok:
            raise RuntimeError(f"Could not write {dst}")

    done_marker.write_text(f"{width}x{height}\n")
    return len(src_frames)


def copy_and_scale_gt(src_seq: Path, dst_seq: Path, sx: float, sy: float) -> None:
    sim_id = src_seq.name
    src_csv = src_seq / f"{sim_id}_gt.csv"
    if not src_csv.exists():
        return
    df = pd.read_csv(src_csv)
    for col in ["img_cx_px", "bb_x1", "bb_x2", "img_r_px"]:
        if col in df.columns:
            df[col] = df[col].astype(float) * sx
    for col in ["img_cy_px", "bb_y1", "bb_y2"]:
        if col in df.columns:
            df[col] = df[col].astype(float) * sy
    # Radius becomes slightly anisotropic after height alignment; keep x-radius
    # because all downstream velocity calibration uses x.
    df.to_csv(dst_seq / f"{sim_id}_gt.csv", index=False)

    src_npz = src_seq / f"{sim_id}_gt.npz"
    if src_npz.exists():
        shutil.copy2(src_npz, dst_seq / src_npz.name)


def write_scaled_metadata_json(src_seq: Path, dst_seq: Path, width: int, height: int,
                               sx: float, sy: float) -> None:
    sim_id = src_seq.name
    src_meta = src_seq / f"{sim_id}_metadata.json"
    if not src_meta.exists():
        return
    meta = read_metadata(src_meta)
    meta.setdefault("preprocessing", {})
    meta["preprocessing"]["q4_resize"] = {
        "width": width,
        "height": height,
        "scale_x": sx,
        "scale_y": sy,
    }
    if "geometry" in meta:
        meta["geometry"]["render_w"] = width
        meta["geometry"]["render_h"] = height
    (dst_seq / f"{sim_id}_metadata.json").write_text(json.dumps(meta, indent=2))


def remap_rpm(raw_rpm: float) -> int:
    mapping = {21: 10, 48: 20, 78: 30, 108: 40}
    return mapping.get(int(round(raw_rpm)), int(round(raw_rpm)))


def clip_starts(n_frames: int, clip_len: int, total_per_sim: int) -> list[int]:
    starts = list(range(0, n_frames - clip_len + 1, clip_len))
    tail = n_frames - clip_len
    if len(starts) < total_per_sim and starts[-1] != tail:
        starts.append(tail)
    if len(starts) < total_per_sim:
        raise ValueError(
            f"Only {len(starts)} clips available for {n_frames} frames; "
            f"need {total_per_sim}"
        )
    return starts[:total_per_sim]


def rows_for_sequence(src_seq: Path, dst_seq: Path, n_frames: int, args) -> list[dict]:
    sim_id = src_seq.name
    meta = read_metadata(src_seq / f"{sim_id}_metadata.json")
    params = meta.get("parameters", {})
    derived = meta.get("derived_kinematics", {})

    raw_rpm = float(params.get("omega_p_rpm", 0.0))
    rpm = remap_rpm(raw_rpm)
    sc_target = float(params.get("sc_target", params.get("SC_TARGET", 0.95)))
    sc_mean = float(derived.get("mean_SC", sc_target))
    fps = float(params.get("fps", 100.0))
    num_shells = int(params.get("num_shells", 0))

    total_per_sim = args.train_per_sim + args.val_per_sim + args.test_per_sim
    starts = clip_starts(n_frames, args.clip_length, total_per_sim)

    rows = []
    for local_idx, start in enumerate(starts):
        if local_idx < args.train_per_sim:
            split = "train"
        elif local_idx < args.train_per_sim + args.val_per_sim:
            split = "val"
        else:
            split = "test"
        rows.append({
            "source_dir": str((dst_seq / "frames").resolve()),
            "start_frame": int(start),
            "end_frame": int(start + args.clip_length),
            "rpm": rpm,
            "raw_rpm": int(round(raw_rpm)),
            "surface_type": "synthetic_c_slip",
            "num_shells": num_shells,
            "fps": fps,
            "source_video": f"{sim_id}.mp4",
            "source_subset": args.group,
            "sim_id": sim_id,
            "regime": "controlled_c_slip",
            "slip_type": "S_C",
            "slip": f"{sc_target:.6f}",
            "sc_target": f"{sc_target:.6f}",
            "sc_mean": f"{sc_mean:.6f}",
            "split": split,
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"No rows for {path}")
    fieldnames = ["clip_id"] + [k for k in rows[0].keys() if k != "clip_id"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, row in enumerate(rows):
            out = dict(row)
            out["clip_id"] = i
            w.writerow(out)


def main():
    args = parse_args()
    src_group = args.input_root / args.group
    dst_group = args.output_root / args.group
    if not src_group.is_dir():
        raise FileNotFoundError(f"Missing input group: {src_group}")

    seqs = sorted([d for d in src_group.iterdir() if d.is_dir()], key=natural_key)
    if not seqs:
        raise RuntimeError(f"No sequences under {src_group}")

    all_rows: list[dict] = []
    manifest = {
        "input_root": str(args.input_root),
        "group": args.group,
        "output_root": str(args.output_root),
        "width": args.width,
        "height": args.height,
        "clip_length": args.clip_length,
        "train_per_sim": args.train_per_sim,
        "val_per_sim": args.val_per_sim,
        "test_per_sim": args.test_per_sim,
        "note": (
            "27 clips per 800-frame sim uses one tail clip at start=770; "
            "tail overlap remains inside the test split."
        ),
        "sequences": [],
    }

    for seq in seqs:
        dst_seq = dst_group / seq.name
        dst_seq.mkdir(parents=True, exist_ok=True)
        first = cv2.imread(str(find_frames(seq / "frames")[0]), cv2.IMREAD_COLOR)
        if first is None:
            raise FileNotFoundError(seq / "frames")
        src_h, src_w = first.shape[:2]
        sx = args.width / float(src_w)
        sy = args.height / float(src_h)

        n_frames = resize_sequence(
            seq, dst_seq, args.width, args.height,
            force=args.force, skip_existing=args.skip_existing,
        )
        copy_and_scale_gt(seq, dst_seq, sx=sx, sy=sy)
        write_scaled_metadata_json(seq, dst_seq, args.width, args.height, sx=sx, sy=sy)

        rows = rows_for_sequence(seq, dst_seq, n_frames, args)
        all_rows.extend(rows)
        manifest["sequences"].append({
            "sim_id": seq.name,
            "n_frames": n_frames,
            "n_clips": len(rows),
            "source_size": [src_w, src_h],
            "target_size": [args.width, args.height],
        })
        print(f"{seq.name}: {n_frames} frames -> {len(rows)} clips")

    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]
    test_rows = [r for r in all_rows if r["split"] == "test"]

    args.output_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_root / "metadata.csv", all_rows)
    write_csv(args.output_root / "train.csv", train_rows)
    write_csv(args.output_root / "val.csv", val_rows)
    write_csv(args.output_root / "test.csv", test_rows)
    (args.output_root / "q4_manifest.json").write_text(json.dumps(manifest, indent=2))

    summary = "\n".join([
        f"sequences: {len(seqs)}",
        f"clips_total: {len(all_rows)}",
        f"train: {len(train_rows)}",
        f"val: {len(val_rows)}",
        f"test: {len(test_rows)}",
        f"resolution: {args.width}x{args.height}",
    ])
    (args.output_root / "splits_summary.txt").write_text(summary + "\n")
    print("\n" + summary)
    print(f"Wrote {args.output_root}")


if __name__ == "__main__":
    main()
