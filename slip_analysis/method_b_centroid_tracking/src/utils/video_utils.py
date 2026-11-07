"""Video processing utilities."""

import cv2
import numpy as np
from pathlib import Path
from typing import Callable, Optional
from tqdm.auto import tqdm


class VideoProcessor:
    """Utility for processing videos."""
    
    def __init__(self, video_path: str):
        """
        Initialize video processor.
        
        Args:
            video_path: Path to input video
        """
        self.video_path = Path(video_path)
        self.cap = cv2.VideoCapture(str(self.video_path))
        
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    def process_video(self, frame_callback: Callable, 
                     output_path: Optional[str] = None,
                     show_progress: bool = True) -> list:
        """
        Process video frame by frame.
        
        Args:
            frame_callback: Function to process each frame
                           Should accept (frame, frame_idx) and return 
                           (processed_frame, frame_data)
            output_path: Path to save output video (optional)
            show_progress: Whether to show progress bar
            
        Returns:
            List of frame data from callback
        """
        results = []
        
        # Setup output writer if needed
        out_writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(output_path, fourcc, self.fps, 
                                        (self.width, self.height))
        
        # Reset video to start
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Process frames
        frame_idx = 0
        pbar = tqdm(total=self.total_frames, 
                   desc="Processing video",
                   disable=not show_progress)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Process frame
            processed_frame, frame_data = frame_callback(frame, frame_idx)
            
            # Save results
            results.append(frame_data)
            
            # Write to output video
            if out_writer is not None:
                out_writer.write(processed_frame)
            
            frame_idx += 1
            pbar.update(1)
        
        pbar.close()
        
        if out_writer is not None:
            out_writer.release()
        
        return results
    
    def get_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        """
        Get a specific frame.
        
        Args:
            frame_idx: Frame index
            
        Returns:
            Frame array or None if failed
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        return frame if ret else None
    
    def __del__(self):
        """Release video capture."""
        if hasattr(self, 'cap'):
            self.cap.release()
    
    @property
    def video_info(self) -> dict:
        """Get video information."""
        return {
            'path': str(self.video_path),
            'fps': self.fps,
            'width': self.width,
            'height': self.height,
            'total_frames': self.total_frames,
            'duration_seconds': self.total_frames / self.fps if self.fps > 0 else 0
        }
