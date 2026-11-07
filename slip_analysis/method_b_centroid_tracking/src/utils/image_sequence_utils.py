"""Image sequence (PNG folder) processor.

Provides an interface-compatible sibling to VideoProcessor for pipelines that
run on rendered frame folders (e.g. Blender simulations).
"""

import re
import cv2
import numpy as np
from pathlib import Path
from typing import Callable, Optional, List
from tqdm.auto import tqdm


def _natural_key(path: Path):
    """Natural sort key: split 'seq_001_0042.png' into ['seq_', 1, '_', 42, '.png']."""
    s = path.name
    return [int(tok) if tok.isdigit() else tok.lower()
            for tok in re.split(r'(\d+)', s)]


class ImageSequenceProcessor:
    """Drop-in replacement for VideoProcessor that reads a folder of images."""

    def __init__(self, frames_dir: str, pattern: str = "*.png", fps: float = 100.0):
        self.frames_dir = Path(frames_dir)
        if not self.frames_dir.is_dir():
            raise ValueError(f"Frames directory not found: {frames_dir}")

        self.frame_paths: List[Path] = sorted(
            self.frames_dir.glob(pattern), key=_natural_key
        )
        if not self.frame_paths:
            raise ValueError(
                f"No frames matching '{pattern}' in {frames_dir}"
            )

        first = cv2.imread(str(self.frame_paths[0]))
        if first is None:
            raise ValueError(f"Could not read first frame: {self.frame_paths[0]}")

        self.height, self.width = first.shape[:2]
        self.fps = fps
        self.total_frames = len(self.frame_paths)
        self.video_path = self.frames_dir  # for parity with VideoProcessor

    def process_video(self, frame_callback: Callable,
                      output_path: Optional[str] = None,
                      show_progress: bool = True) -> list:
        results = []

        out_writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(
                output_path, fourcc, self.fps, (self.width, self.height)
            )

        pbar = tqdm(total=self.total_frames,
                    desc="Processing frames",
                    disable=not show_progress)

        for frame_idx, fp in enumerate(self.frame_paths):
            frame = cv2.imread(str(fp))
            if frame is None:
                pbar.update(1)
                continue

            processed_frame, frame_data = frame_callback(frame, frame_idx)
            results.append(frame_data)

            if out_writer is not None:
                out_writer.write(processed_frame)

            pbar.update(1)

        pbar.close()
        if out_writer is not None:
            out_writer.release()

        return results

    def get_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        if not 0 <= frame_idx < self.total_frames:
            return None
        return cv2.imread(str(self.frame_paths[frame_idx]))

    @property
    def video_info(self) -> dict:
        return {
            'path': str(self.frames_dir),
            'fps': self.fps,
            'width': self.width,
            'height': self.height,
            'total_frames': self.total_frames,
            'duration_seconds': self.total_frames / self.fps if self.fps > 0 else 0,
        }
