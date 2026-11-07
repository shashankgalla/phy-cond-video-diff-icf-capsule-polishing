"""Results management for organized output storage."""

import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime


class ResultsManager:
    """Manager for organizing and saving results."""
    
    def __init__(self, output_dir: str, experiment_name: Optional[str] = None):
        """
        Initialize results manager.
        
        Args:
            output_dir: Base output directory
            experiment_name: Name of experiment (default: timestamp)
        """
        self.output_dir = Path(output_dir)
        
        if experiment_name is None:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.experiment_dir = self.output_dir / experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.tracks_dir = self.experiment_dir / "tracks"
        self.tracks_dir.mkdir(exist_ok=True)
        
        self.plots_dir = self.experiment_dir / "plots"
        self.plots_dir.mkdir(exist_ok=True)
        
        self.videos_dir = self.experiment_dir / "videos"
        self.videos_dir.mkdir(exist_ok=True)
        
        self.data_dir = self.experiment_dir / "data"
        self.data_dir.mkdir(exist_ok=True)
    
    def save_track_data(self, track_id: int, track_frames: List[Dict],
                       velocity_data: Optional[List[Dict]] = None):
        """
        Save data for a single track.
        
        Args:
            track_id: Track ID
            track_frames: List of track frame data
            velocity_data: Velocity data (optional)
        """
        track_dir = self.tracks_dir / f"track_{track_id}"
        track_dir.mkdir(exist_ok=True)
        
        # Save track frames
        track_df = pd.DataFrame(track_frames)
        track_df.to_csv(track_dir / "track_data.csv", index=False)
        track_df.to_excel(track_dir / "track_data.xlsx", index=False)
        
        # Save velocity data if available
        if velocity_data:
            velocity_df = pd.DataFrame(velocity_data)
            velocity_df.to_csv(track_dir / "velocity_data.csv", index=False)
            velocity_df.to_excel(track_dir / "velocity_data.xlsx", index=False)
        
        # Save combined JSON
        combined_data = {
            'track_id': track_id,
            'track_frames': track_frames,
            'velocity_data': velocity_data if velocity_data else []
        }
        
        with open(track_dir / "track_complete.json", 'w') as f:
            json.dump(combined_data, f, indent=2, default=str)
        
        return track_dir
    
    def save_summary(self, summary_data: Dict, filename: str = "summary.json"):
        """
        Save summary statistics.
        
        Args:
            summary_data: Summary dictionary
            filename: Output filename
        """
        with open(self.experiment_dir / filename, 'w') as f:
            json.dump(summary_data, f, indent=2, default=str)
    
    def save_all_tracks_data(self, all_tracks_data: List[Dict], 
                            all_velocity_data: List[Dict]):
        """
        Save combined data for all tracks.
        
        Args:
            all_tracks_data: List of all track data
            all_velocity_data: List of all velocity data
        """
        # Save as CSV/Excel
        if all_velocity_data:
            velocity_df = pd.DataFrame(all_velocity_data)
            velocity_df.to_csv(self.data_dir / "all_tracks_velocity.csv", 
                             index=False)
            velocity_df.to_excel(self.data_dir / "all_tracks_velocity.xlsx", 
                               index=False)
        
        # Save track summary
        track_summary_df = pd.DataFrame(all_tracks_data)
        track_summary_df.to_csv(self.data_dir / "all_tracks_summary.csv", 
                               index=False)
        track_summary_df.to_excel(self.data_dir / "all_tracks_summary.xlsx", 
                                 index=False)
    
    def save_config(self, config: Dict):
        """
        Save configuration used for the experiment.
        
        Args:
            config: Configuration dictionary
        """
        with open(self.experiment_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=2)
    
    def get_track_dir(self, track_id: int) -> Path:
        """Get directory for a specific track."""
        return self.tracks_dir / f"track_{track_id}"
    
    def get_video_path(self, name: str) -> Path:
        """Get path for a video file."""
        return self.videos_dir / name
    
    def get_plot_path(self, name: str) -> Path:
        """Get path for a plot file."""
        return self.plots_dir / name
