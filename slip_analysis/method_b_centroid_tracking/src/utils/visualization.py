"""Visualization utilities for tracking and velocity analysis."""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import List, Dict, Optional, Tuple
import pandas as pd


class TrackingVisualizer:
    """Visualizer for tracking results."""
    
    @staticmethod
    def visualize_frame(frame: np.ndarray, tracks: List[Dict], 
                       show_uncertainty: bool = True) -> np.ndarray:
        """
        Visualize tracks on a frame.
        
        Args:
            frame: Input frame
            tracks: List of track dictionaries
            show_uncertainty: Whether to show uncertainty indicators
            
        Returns:
            Annotated frame
        """
        vis_frame = frame.copy()
        
        for track in tracks:
            bbox = track['bbox']
            track_id = track['track_id']
            confidence = track['confidence']
            
            # Draw bounding box
            x1, y1, x2, y2 = map(int, bbox)
            
            # Color based on confidence
            if confidence > 0.7:
                color = (0, 255, 0)  # Green
            elif confidence > 0.5:
                color = (0, 255, 255)  # Yellow
            else:
                color = (0, 0, 255)  # Red
            
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw track ID and confidence
            label = f"ID:{track_id} ({confidence:.2f})"
            cv2.putText(vis_frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw uncertainty indicator
            if show_uncertainty and 'uncertainty_data' in track:
                unc_data = track['uncertainty_data']
                if 'agreement' in unc_data:
                    agreement = unc_data['agreement']
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    radius = max(3, int(10 * (1 - agreement)))
                    cv2.circle(vis_frame, (center_x, center_y), radius, 
                             (255, 255, 255), -1)
        
        return vis_frame


class VelocityPlotter:
    """Plotter for velocity analysis with uncertainty."""
    
    @staticmethod
    def plot_velocity_with_uncertainty(velocity_data: List[Dict], 
                                      track_id: int,
                                      save_path: Optional[str] = None) -> Figure:
        """
        Create velocity plot with uncertainty bounds.
        
        Args:
            velocity_data: List of velocity records
            track_id: Track ID
            save_path: Path to save figure (optional)
            
        Returns:
            Matplotlib figure
        """
        if not velocity_data:
            return None
        
        velocity_df = pd.DataFrame(velocity_data)
        
        fig = plt.figure(figsize=(12, 8))
        
        # Plot 1: Tangential Velocity with Uncertainty Bounds
        plt.subplot(2, 2, 1)
        time_s = velocity_df['time_s']
        velocity = velocity_df['tangential_velocity_mm_s']
        
        if 'velocity_uncertainty_mm_s' in velocity_df.columns:
            velocity_uncertainty = velocity_df['velocity_uncertainty_mm_s']
            
            # Plot velocity line
            plt.plot(time_s, velocity, 'b-', linewidth=2, 
                    label='Tangential Velocity')
            
            # Plot uncertainty bounds
            plt.fill_between(time_s, 
                           velocity - velocity_uncertainty,
                           velocity + velocity_uncertainty,
                           alpha=0.3, color='blue', 
                           label='Uncertainty Bounds (±1σ)')
            
            # Plot 2σ bounds
            plt.fill_between(time_s, 
                           velocity - 2*velocity_uncertainty,
                           velocity + 2*velocity_uncertainty,
                           alpha=0.15, color='blue', 
                           label='95% Confidence (±2σ)')
            
            # Color points by quality
            if 'velocity_quality' in velocity_df.columns:
                quality = velocity_df['velocity_quality']
                scatter = plt.scatter(time_s, velocity, c=quality, 
                                    cmap='RdYlGn', s=30, alpha=0.8, 
                                    edgecolors='black', linewidth=0.5)
                plt.colorbar(scatter, label='Velocity Quality')
        else:
            plt.plot(time_s, velocity, 'b-', linewidth=2)
        
        plt.xlabel('Time (s)')
        plt.ylabel('Tangential Velocity (mm/s)')
        plt.title(f'Track {track_id}: Velocity with Uncertainty Bounds')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Angular Velocity
        if 'omega_rad_s' in velocity_df.columns:
            plt.subplot(2, 2, 2)
            omega = velocity_df['omega_rad_s']
            plt.plot(time_s, omega, 'r-', linewidth=2)
            
            if 'omega_uncertainty' in velocity_df.columns:
                omega_uncertainty = velocity_df['omega_uncertainty']
                plt.fill_between(time_s, 
                               omega - omega_uncertainty,
                               omega + omega_uncertainty,
                               alpha=0.3, color='red')
            
            plt.xlabel('Time (s)')
            plt.ylabel('Angular Velocity (rad/s)')
            plt.title(f'Track {track_id}: Angular Velocity')
            plt.grid(True, alpha=0.3)
        
        # Plot 3: RPM
        if 'rpm' in velocity_df.columns:
            plt.subplot(2, 2, 3)
            rpm = velocity_df['rpm']
            plt.plot(time_s, rpm, 'g-', linewidth=2)
            
            if 'rpm_uncertainty' in velocity_df.columns:
                rpm_uncertainty = velocity_df['rpm_uncertainty']
                plt.fill_between(time_s, 
                               rpm - rpm_uncertainty,
                               rpm + rpm_uncertainty,
                               alpha=0.3, color='green')
            
            plt.xlabel('Time (s)')
            plt.ylabel('RPM')
            plt.title(f'Track {track_id}: RPM')
            plt.grid(True, alpha=0.3)
        
        # Plot 4: Relative Uncertainty
        if 'relative_uncertainty_velocity' in velocity_df.columns:
            plt.subplot(2, 2, 4)
            relative_uncertainty = velocity_df['relative_uncertainty_velocity'] * 100
            
            plt.plot(time_s, relative_uncertainty, 'purple', 
                    marker='o', markersize=4, alpha=0.7)
            plt.axhline(y=10, color='r', linestyle='--', alpha=0.5, 
                       label='10% Threshold')
            plt.axhline(y=5, color='orange', linestyle='--', alpha=0.5, 
                       label='5% Threshold')
            
            plt.xlabel('Time (s)')
            plt.ylabel('Relative Uncertainty (%)')
            plt.title(f'Track {track_id}: Velocity Uncertainty Analysis')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)  # Close figure to free memory
        
        return fig
    
    @staticmethod
    def plot_velocity_comparison(all_velocity_data: pd.DataFrame,
                                save_path: Optional[str] = None) -> Figure:
        """
        Create velocity comparison plot for all tracks.
        
        Args:
            all_velocity_data: DataFrame with velocity data for all tracks
            save_path: Path to save figure (optional)
            
        Returns:
            Matplotlib figure
        """
        fig = plt.figure(figsize=(15, 10))
        
        # Plot velocity vs time for all tracks
        for track_id in all_velocity_data['track_id'].unique():
            track_data = all_velocity_data[all_velocity_data['track_id'] == track_id]
            plt.plot(track_data['time_s'], 
                    track_data['tangential_velocity_mm_s'], 
                    marker='o', markersize=4, 
                    label=f'Track {track_id}', alpha=0.8)
        
        plt.xlabel('Time (s)')
        plt.ylabel('Tangential Velocity (mm/s)')
        plt.title('Tangential Velocity vs Time for All Tracks')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)  # Close figure to free memory
        
        return fig
