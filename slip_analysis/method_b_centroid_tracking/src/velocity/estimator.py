"""
Velocity estimator with comprehensive uncertainty propagation.
"""

import numpy as np
from typing import List, Dict, Optional

from .uncertainty_propagation import (
    calculate_theta_variance_comprehensive,
    calculate_theta_variance_enhanced,
    get_theta_variance_method
)


class VelocityEstimator:
    """
    Velocity estimator for circular motion with uncertainty propagation.
    
    Mathematical foundation:
    - Position uncertainty σ_x propagates through angular position
    - Angular uncertainty propagates to velocity
    - Full covariance matrices are properly handled
    """
    
    def __init__(self, fps: float, x_min: float, x_max: float, scale: float,
                 propagation_method: str = 'enhanced',
                 monte_carlo_samples: int = 1000,
                 singularity_threshold: float = 0.95):
        """
        Initialize velocity estimator.
        
        Args:
            fps: Video frames per second
            x_min: Minimum x coordinate of circular path
            x_max: Maximum x coordinate of circular path
            scale: Scale factor (mm/pixel)
            propagation_method: Uncertainty propagation method
                ('comprehensive', 'first_order', 'corrected', 'monte_carlo', 'enhanced')
            monte_carlo_samples: Number of MC samples (for monte_carlo/enhanced methods)
            singularity_threshold: |cos(θ)| threshold for switching to MC (for enhanced)
        """
        self.fps = fps
        self.dt = 1.0 / fps
        self.x_min = x_min
        self.x_max = x_max
        self.scale = scale
        self.propagation_method = propagation_method
        self.monte_carlo_samples = monte_carlo_samples
        self.singularity_threshold = singularity_threshold
        
        # Calculate circular motion parameters
        self.A_px = (x_max - x_min) / 2.0
        self.x_center = (x_max + x_min) / 2.0
        self.A_mm = self.A_px * scale
    
    def angle_from_x(self, x_pixel: float) -> float:
        """Calculate angle from x-pixel position."""
        cos_theta = np.clip((x_pixel - self.x_center) / self.A_px, -1.0, 1.0)
        return np.arccos(cos_theta)
    
    def calculate_velocity(self, track_frames: List[Dict], 
                          with_uncertainty: bool = True) -> List[Dict]:
        """
        Calculate velocity parameters for a track.
        
        Args:
            track_frames: List of track frame data dictionaries
            with_uncertainty: Whether to calculate uncertainty
            
        Returns:
            List of velocity records with uncertainty if enabled
        """
        if with_uncertainty:
            return self._calculate_with_uncertainty(track_frames)
        else:
            return self._calculate_basic(track_frames)
    
    def _calculate_basic(self, track_frames: List[Dict]) -> List[Dict]:
        """Calculate basic velocity without uncertainty."""
        # Extract center x positions
        x_positions = []
        for frame_data in track_frames:
            bbox = frame_data['bbox']
            center_x = (bbox[0] + bbox[2]) / 2.0
            x_positions.append(center_x)
        
        # Calculate velocity parameters
        velocity_records = []
        for i in range(1, len(x_positions)):
            x_prev = x_positions[i - 1]
            x_curr = x_positions[i]
            
            theta_prev = self.angle_from_x(x_prev)
            theta_curr = self.angle_from_x(x_curr)
            
            # Calculate angular change
            dtheta = ((theta_curr - theta_prev + np.pi) % (2 * np.pi)) - np.pi
            omega = abs(dtheta) / self.dt
            rpm = omega * 60.0 / (2 * np.pi)
            v_mm_s = omega * self.A_mm
            
            velocity_records.append({
                'frame': track_frames[i]['frame'],
                'time_s': track_frames[i]['frame'] * self.dt,
                'x_pixel': x_curr,
                'center_x': x_curr,
                'theta_rad': theta_curr,
                'dtheta_rad': dtheta,
                'omega_rad_s': omega,
                'rpm': rpm,
                'tangential_velocity_mm_s': v_mm_s,
                'confidence': track_frames[i]['confidence'],
                'uncertainty_agreement': track_frames[i]['uncertainty_data'].get('agreement', 1.0)
            })
        
        return velocity_records
    
    def _calculate_with_uncertainty(self, track_frames: List[Dict]) -> List[Dict]:
        """
        Calculate velocity with comprehensive uncertainty propagation.
        
        Mathematical approach:
        1. Extract position uncertainty from covariance matrices
        2. Propagate through angular position: σ_θ = f(σ_x)
        3. Propagate through angular velocity: σ_ω = σ_Δθ / Δt
        4. Propagate to tangential velocity: σ_v = σ_ω × A_mm
        """
        # Extract center x positions and uncertainties
        x_positions = []
        x_uncertainties = []
        confidences = []
        agreements = []
        
        for frame_data in track_frames:
            bbox = frame_data['bbox']
            center_x = (bbox[0] + bbox[2]) / 2.0
            x_positions.append(center_x)
            
            # Extract uncertainty information
            uncertainty_data = frame_data.get('uncertainty_data', {})
            
            # Get position uncertainty from covariance matrix if available
            covariance = frame_data.get('covariance', None)
            if covariance is not None and hasattr(covariance, '__len__'):
                # Convert to numpy array if it's a list
                if isinstance(covariance, list):
                    covariance = np.array(covariance)
                    if len(covariance) == 16:  # Flattened 4x4 matrix
                        covariance = covariance.reshape(4, 4)
                
                # Extract x-position uncertainty from covariance
                if covariance.shape == (4, 4):
                    # For [x1, y1, x2, y2] format
                    sigma_x1 = np.sqrt(covariance[0, 0])
                    sigma_x2 = np.sqrt(covariance[2, 2])
                    sigma_x_center = np.sqrt((sigma_x1**2 + sigma_x2**2) / 4)
                    x_uncertainties.append(sigma_x_center)
                else:
                    x_uncertainties.append(2.0)  # Default
            else:
                # Use agreement score to estimate uncertainty
                agreement = uncertainty_data.get('agreement', 1.0)
                confidence = frame_data.get('confidence', 0.5)
                
                base_uncertainty = 1.0 / (confidence + 0.1)
                agreement_factor = 1.0 + 2.0 * (1.0 - agreement)
                estimated_uncertainty = base_uncertainty * agreement_factor
                x_uncertainties.append(estimated_uncertainty)
            
            confidences.append(frame_data.get('confidence', 0.5))
            agreements.append(uncertainty_data.get('agreement', 1.0))
        
        # Check if we have enough frames
        if len(x_positions) < 2:
            return []
        
        # Calculate velocity with comprehensive uncertainty propagation
        velocity_records = []
        for i in range(1, len(x_positions)):
            x_prev = x_positions[i - 1]
            x_curr = x_positions[i]
            sigma_x_prev = x_uncertainties[i - 1]
            sigma_x_curr = x_uncertainties[i]
            
            # Calculate angles
            theta_prev = self.angle_from_x(x_prev)
            theta_curr = self.angle_from_x(x_curr)
            
            # Calculate angular uncertainties using configured method
            if self.propagation_method == 'enhanced':
                # Enhanced method with automatic Delta/Monte Carlo switching
                uncertainty_prev = calculate_theta_variance_enhanced(
                    x_prev, sigma_x_prev, self.A_px, self.x_center, 
                    self.monte_carlo_samples
                )
                uncertainty_curr = calculate_theta_variance_enhanced(
                    x_curr, sigma_x_curr, self.A_px, self.x_center,
                    self.monte_carlo_samples
                )
                sigma_theta_prev = uncertainty_prev['sigma_theta']
                sigma_theta_curr = uncertainty_curr['sigma_theta']
                
                # Store method diagnostic information
                theta_uncertainty_prev = uncertainty_prev
                theta_uncertainty_curr = uncertainty_curr
            else:
                # Use selected method (comprehensive, first_order, corrected, monte_carlo)
                theta_method = get_theta_variance_method(self.propagation_method)
                
                if self.propagation_method == 'monte_carlo':
                    sigma_theta_prev = theta_method(
                        x_prev, sigma_x_prev, self.A_px, self.x_center,
                        self.monte_carlo_samples
                    )
                    sigma_theta_curr = theta_method(
                        x_curr, sigma_x_curr, self.A_px, self.x_center,
                        self.monte_carlo_samples
                    )
                else:
                    sigma_theta_prev = theta_method(
                        x_prev, sigma_x_prev, self.A_px, self.x_center
                    )
                    sigma_theta_curr = theta_method(
                        x_curr, sigma_x_curr, self.A_px, self.x_center
                    )
                
                # For non-enhanced methods, create simple diagnostic info
                theta_uncertainty_prev = {
                    'sigma_theta': sigma_theta_prev,
                    'method_used': self.propagation_method,
                    'cos_theta': (x_prev - self.x_center) / self.A_px,
                    'is_singular': False,
                    'abs_cos_theta': abs((x_prev - self.x_center) / self.A_px)
                }
                theta_uncertainty_curr = {
                    'sigma_theta': sigma_theta_curr,
                    'method_used': self.propagation_method,
                    'cos_theta': (x_curr - self.x_center) / self.A_px,
                    'is_singular': False,
                    'abs_cos_theta': abs((x_curr - self.x_center) / self.A_px)
                }
            
            # Calculate angular change with uncertainty
            dtheta = ((theta_curr - theta_prev + np.pi) % (2 * np.pi)) - np.pi
            sigma_dtheta = np.sqrt(sigma_theta_prev**2 + sigma_theta_curr**2)
            
            # Calculate velocities
            omega = abs(dtheta) / self.dt
            rpm = omega * 60.0 / (2 * np.pi)
            v_mm_s = omega * self.A_mm
            
            # Calculate velocity uncertainties
            sigma_omega = sigma_dtheta / self.dt
            sigma_rpm = sigma_omega * 60.0 / (2 * np.pi)
            sigma_v_mm_s = sigma_omega * self.A_mm
            
            # Calculate relative uncertainties
            relative_uncertainty_v = sigma_v_mm_s / (v_mm_s + 1e-6)
            relative_uncertainty_omega = sigma_omega / (omega + 1e-6)
            
            # Quality metrics
            velocity_quality = confidences[i] * agreements[i] * (1.0 - relative_uncertainty_v)
            
            # Store comprehensive velocity record
            velocity_record = {
                'frame': track_frames[i]['frame'] if i < len(track_frames) else i,
                'time_s': track_frames[i]['frame'] * self.dt,  # FIXED: Use actual frame number, not loop index
                'x_pixel': x_curr,
                'center_x': x_curr,
                'x_uncertainty': sigma_x_curr,
                'theta_rad': theta_curr,
                'theta_uncertainty': sigma_theta_curr,
                'theta_uncertainty_prev': theta_uncertainty_prev,
                'theta_uncertainty_curr': theta_uncertainty_curr,
                'dtheta_rad': dtheta,
                'dtheta_uncertainty': sigma_dtheta,
                'omega_rad_s': omega,
                'omega_uncertainty': sigma_omega,
                'rpm': rpm,
                'rpm_uncertainty': sigma_rpm,
                'tangential_velocity_mm_s': v_mm_s,
                'velocity_uncertainty_mm_s': sigma_v_mm_s,
                'relative_uncertainty_omega': relative_uncertainty_omega,
                'relative_uncertainty_velocity': relative_uncertainty_v,
                'confidence': confidences[i],
                'uncertainty_agreement': agreements[i],
                'velocity_quality': velocity_quality,
                'propagation_method': self.propagation_method
            }
            
            velocity_records.append(velocity_record)
        
        return velocity_records
