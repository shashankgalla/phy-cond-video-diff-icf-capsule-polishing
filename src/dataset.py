"""
PyTorch Dataset for polishing video clips.
Returns video clips conditioned on physics parameters (RPM, surface type).
"""

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class PolishingVideoDataset(Dataset):
    """
    Dataset that loads 25-frame video clips from polishing videos,
    applies spatial crops and augmentations, and returns physics parameters.
    """

    # Surface type encoding
    SURFACE_TYPES = {"smooth": 0, "regular": 1, "baseline": 0}

    # RPM normalization range
    RPM_MIN = 10.0
    RPM_MAX = 40.0

    # Default raw head-contact slip S_C for training data.
    # All baseline videos use high head-contact slip (~0.95).
    DEFAULT_SLIP = 0.95

    # Beta sampling defaults — mean ≈ 0.95, std ≈ 0.015, support effectively
    # [0.92, 0.98]. Models slip as a narrow distribution around the physical
    # glued-shell value rather than a point mass, so L_ratio receives
    # per-sample variation in S_C even with a single-regime dataset.
    SLIP_BETA_A = 199.5
    SLIP_BETA_B = 10.5

    def __init__(
        self,
        metadata_csv,
        crop_width=736,
        crop_height=184,
        output_width=0,
        output_height=0,
        resize_factor=0.25,
        no_crop=True,
        clips_per_sample=3,  # spatial crops per temporal clip
        augment=True,
        temporal_subsample=1,  # 1 = no subsampling, 2 = every other frame, etc.
        num_frames=14,  # max frames per clip (reduce for VRAM)
        split=None,     # None | "train" | "val" | "test"
                        # If split CSV (<dir>/train.csv etc.) exists it is used;
                        # otherwise falls back to full metadata_csv (legacy).
        slip_stochastic=True,   # sample S_C from Beta(a, b) each __getitem__
        slip_beta_a=None,       # None → SLIP_BETA_A
        slip_beta_b=None,       # None → SLIP_BETA_B
        # Legacy support
        crop_size=None,
        output_size=None,
    ):
        # Slip sampling config
        self.slip_stochastic = bool(slip_stochastic)
        self.slip_beta_a = float(slip_beta_a) if slip_beta_a is not None \
            else self.SLIP_BETA_A
        self.slip_beta_b = float(slip_beta_b) if slip_beta_b is not None \
            else self.SLIP_BETA_B
        # Handle legacy single-size args
        if crop_size is not None:
            crop_width = crop_size
            crop_height = crop_size
        if output_size is not None:
            output_width = output_size
            output_height = output_size

        self.crop_width = crop_width
        self.crop_height = crop_height
        self.output_width = output_width
        self.output_height = output_height
        self.resize_factor = resize_factor
        self.no_crop = no_crop
        self.clips_per_sample = clips_per_sample
        self.augment = augment
        self.temporal_subsample = temporal_subsample
        self.num_frames = num_frames

        # Resolve which CSV to load
        csv_path = Path(metadata_csv)
        if split is not None:
            split_csv = csv_path.parent / f"{split}.csv"
            if split_csv.exists():
                csv_path = split_csv
            else:
                import warnings
                warnings.warn(
                    f"Split file {split_csv} not found; falling back to {csv_path}. "
                    "Run: python scripts/make_splits.py"
                )

        # Load metadata
        self.clips = []
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.clips.append({
                    "clip_id": int(row["clip_id"]) if row.get("clip_id", "") != "" else len(self.clips),
                    "source_dir": row["source_dir"],
                    "start_frame": int(row["start_frame"]),
                    "end_frame": int(row["end_frame"]),
                    "rpm": float(row["rpm"]),
                    "surface_type": row["surface_type"],
                    "fps": float(row["fps"]),
                    "slip": row.get("slip", ""),
                    "regime": row.get("regime", "original"),
                    "slip_type": row.get("slip_type", "S_C"),
                    "sim_id": row.get("sim_id", ""),
                })

        # Expand clips by spatial crops
        self.samples = []
        for clip in self.clips:
            for _ in range(clips_per_sample):
                self.samples.append(clip)

        # Auto-configure output size from data if not explicitly set.
        if self.clips and (self.output_width <= 0 or self.output_height <= 0):
            self.output_width, self.output_height = self._infer_output_size()

    def __len__(self):
        return len(self.samples)

    def _normalize_rpm(self, rpm):
        return (rpm - self.RPM_MIN) / (self.RPM_MAX - self.RPM_MIN)

    def _load_frames(self, source_dir, start, end):
        """Load frames from disk as numpy array [T, H, W, C]."""
        frames = []
        indices = list(range(start, end, self.temporal_subsample))
        # Limit to num_frames
        if len(indices) > self.num_frames:
            indices = indices[:self.num_frames]
        for idx in indices:
            path = Path(source_dir) / f"frame_{idx:06d}.png"
            # Follow symlinks
            frame = cv2.imread(str(path))
            if frame is None:
                raise FileNotFoundError(f"Could not read {path}")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        return np.stack(frames)  # [T, H, W, C]

    @staticmethod
    def _align_to_vae_grid(x):
        """Keep dimensions VAE- and codec-friendly (multiple of 16, at least 16)."""
        return max(16, (int(x) // 16) * 16)

    def _infer_output_size(self):
        """Infer 1/4 resolution from the first available frame in metadata."""
        first = self.clips[0]
        frame0 = Path(first["source_dir"]) / f"frame_{first['start_frame']:06d}.png"
        img = cv2.imread(str(frame0))
        if img is None:
            raise FileNotFoundError(f"Could not infer output size from {frame0}")
        h, w = img.shape[:2]
        out_w = self._align_to_vae_grid(w * self.resize_factor)
        out_h = self._align_to_vae_grid(h * self.resize_factor)
        return out_w, out_h

    def _random_crop(self, frames):
        """Apply random rectangular crop to all frames consistently."""
        _, h, w, _ = frames.shape
        crop_h = min(h, self.crop_height)
        crop_w = min(w, self.crop_width)
        x = random.randint(0, max(0, w - crop_w))
        y = random.randint(0, max(0, h - crop_h))
        frames = frames[:, y:y + crop_h, x:x + crop_w, :]
        return frames

    def _resize(self, frames):
        """Resize frames to output_width x output_height."""
        resized = []
        for f in frames:
            r = cv2.resize(f, (self.output_width, self.output_height),
                           interpolation=cv2.INTER_LINEAR)
            resized.append(r)
        return np.stack(resized)

    def _augment(self, frames):
        """Apply data augmentation."""
        # Random horizontal flip
        if random.random() > 0.5:
            frames = frames[:, :, ::-1, :].copy()

        # Slight brightness jitter
        if random.random() > 0.5:
            factor = random.uniform(0.9, 1.1)
            frames = np.clip(frames * factor, 0, 255).astype(np.uint8)

        return frames

    def __getitem__(self, idx):
        clip = self.samples[idx]

        # Load frames
        frames = self._load_frames(
            clip["source_dir"], clip["start_frame"], clip["end_frame"]
        )

        # Keep full frame by default for speed-sensitive kinematic cues.
        if not self.no_crop:
            frames = self._random_crop(frames)

        # Resize to output_size
        frames = self._resize(frames)

        # Augment
        if self.augment:
            frames = self._augment(frames)

        # Convert to tensor: [T, C, H, W], float32 [0, 1]
        frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0

        # Conditioning image is the first frame
        cond_image = frames_tensor[0]  # [C, H, W]

        # Physics parameters: (rpm_norm, slip_raw). Slip is passed RAW (not
        # normalized) so the Fourier encoder sees the true S_C value.
        rpm_norm = self._normalize_rpm(clip["rpm"])
        # If the CSV provides per-clip slip, honour it. Otherwise sample from
        # the Beta-distributed prior around the default (glued-shell) S_C so
        # L_ratio sees per-sample variation in S_C even though the dataset is
        # a single-regime collection.
        csv_slip = clip.get("slip", None)
        if csv_slip is not None and csv_slip != "":
            slip_raw = float(csv_slip)
        elif self.slip_stochastic:
            slip_raw = float(random.betavariate(self.slip_beta_a, self.slip_beta_b))
        else:
            slip_raw = float(self.DEFAULT_SLIP)

        physics_params = torch.tensor(
            [rpm_norm, slip_raw],
            dtype=torch.float32,
        )

        return {
            "video": frames_tensor,        # [T, C, H, W]
            "cond_image": cond_image,       # [C, H, W]
            "physics_params": physics_params,  # [2] — (rpm_norm, slip_raw)
            "rpm": clip["rpm"],
            "surface_type": clip["surface_type"],
            "regime": clip["regime"],
            "slip_type": clip["slip_type"],
            "sim_id": clip["sim_id"],
            "clip_id": clip["clip_id"],
            "fps": clip["fps"],
        }


def get_train_val_split(metadata_csv, val_ratio=0.1, seed=42):
    """
    Split dataset into train/val. Hold out some videos for validation:
    - 1 regular video (regular_30rpm_30fr.avi)
    - Some clips from multi-RPM at each RPM
    """
    all_clips = []
    with open(metadata_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_clips.append(row)

    rng = random.Random(seed)

    # Hold out ~10% of clips per RPM for validation
    train_clips = []
    val_clips = []
    from collections import defaultdict
    by_rpm = defaultdict(list)
    for clip in all_clips:
        by_rpm[clip["rpm"]].append(clip)

    for rpm, clips in by_rpm.items():
        rng.shuffle(clips)
        n_val = max(1, int(len(clips) * val_ratio))
        val_clips.extend(clips[:n_val])
        train_clips.extend(clips[n_val:])

    return train_clips, val_clips


if __name__ == "__main__":
    # Quick test
    project_root = Path(__file__).resolve().parent.parent
    meta_csv = project_root / "data" / "metadata.csv"

    dataset = PolishingVideoDataset(
        metadata_csv=str(meta_csv),
        crop_width=736,
        crop_height=184,
        output_width=512,
        output_height=128,
        clips_per_sample=1,  # 1 for testing
        augment=False,
    )

    print(f"Dataset size: {len(dataset)}")

    sample = dataset[0]
    print(f"Video shape: {sample['video'].shape}")
    print(f"Cond image shape: {sample['cond_image'].shape}")
    print(f"Physics params: {sample['physics_params']}")
    print(f"RPM: {sample['rpm']}, Surface: {sample['surface_type']}")

    # Test a few samples
    for i in [0, 100, 500, 1000, 2000]:
        if i < len(dataset):
            s = dataset[i]
            print(f"  Sample {i}: video={s['video'].shape}, rpm={s['rpm']}, "
                  f"surface={s['surface_type']}, params={s['physics_params'].tolist()}")
