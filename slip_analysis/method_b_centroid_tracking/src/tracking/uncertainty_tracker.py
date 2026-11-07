"""Uncertainty-aware tracker wrapper."""

import numpy as np
from typing import Dict, List

from .bytetracker import ByteTracker


class UncertaintyAwareTracker:
    """ByteTracker with uncertainty-aware detection handling."""
    
    def __init__(self, track_thresh=0.4, high_thresh=0.5, match_thresh=0.6,
                 low_thresh=0.1, track_buffer=50, 
                 association_method='mahalanobis_iou',
                 iou_weight=0.9, mahal_weight=0.1):
        """
        Initialize uncertainty-aware tracker.
        
        Args:
            track_thresh: Track initialization threshold
            high_thresh: High confidence threshold
            match_thresh: Matching threshold
            low_thresh: Low confidence threshold
            track_buffer: Track buffer size
            association_method: Association cost method
            iou_weight: Weight for IoU component (λ_IoU, default 0.9)
            mahal_weight: Weight for Mahalanobis component (λ_M, default 0.1)
        """
        self.track_thresh = track_thresh
        self.high_thresh = high_thresh
        self.match_thresh = match_thresh
        self.low_thresh = low_thresh
        self.track_buffer = track_buffer
        self.iou_weight = iou_weight
        self.mahal_weight = mahal_weight
        
        # Initialize the core ByteTracker with association weights
        self.bytetracker = ByteTracker(
            track_thresh=track_thresh,
            high_thresh=high_thresh,
            match_thresh=match_thresh,
            low_thresh=low_thresh,
            track_buffer=track_buffer,
            association_method=association_method,
            iou_weight=iou_weight,
            mahal_weight=mahal_weight
        )
    
    def _extract_covariance_4x4(self, uncertainty_dict: Dict, 
                                detection_idx: int) -> np.ndarray:
        """
        Extract 4x4 covariance matrix from uncertainty data.
        Matches notebook implementation.
        """
        try:
            # Get the covariance matrix
            box_cov = uncertainty_dict.get('box_cov', [])
            positional_std = uncertainty_dict.get('positional_std', [])
            score_std = uncertainty_dict.get('score_std', [])
            
            if len(box_cov) > detection_idx:
                cov = box_cov[detection_idx]
                
                # Handle different covariance matrix shapes
                if cov.shape == (4, 4):
                    return cov
                elif cov.shape == (8, 8):
                    # Extract the top-left 4x4 portion (position/size uncertainty)
                    return cov[:4, :4]
            
            # Fallback: Create 4x4 from positional standard deviations
            if len(positional_std) > detection_idx:
                pos_std = positional_std[detection_idx]
                if len(pos_std) >= 4:
                    # Create diagonal covariance matrix from standard deviations
                    variance = pos_std[:4] ** 2
                    cov_matrix = np.diag(variance)
                    return cov_matrix
            
            # Use score standard deviation if available
            if len(score_std) > detection_idx:
                std_val = score_std[detection_idx]
                # Scale by box size for position uncertainty
                base_uncertainty = max(0.1, std_val * 50)  # Scale factor
                cov_matrix = np.eye(4) * base_uncertainty
                return cov_matrix
            
            # Final fallback
            return np.eye(4) * 1.0  # Default uncertainty
            
        except Exception as e:
            return np.eye(4) * 1.0  # Default uncertainty
    
    def update(self, uncertainty_detections: Dict) -> List[Dict]:
        """
        Update with uncertainty-aware detections.
        
        Args:
            uncertainty_detections: Dictionary from uncertainty estimator or
                                   list of detection dictionaries
                                   
        Returns:
            List of active tracks
        """
        # Handle case where no detections
        if not uncertainty_detections or len(uncertainty_detections) == 0:
            return self.bytetracker.update([])
        
        # Check if it's the dictionary format from uncertainty estimator
        if isinstance(uncertainty_detections, dict) and 'box_mean' in uncertainty_detections:
            # Convert uncertainty dictionary to individual detection format
            detections = []
            boxes = uncertainty_detections['box_mean']
            scores = uncertainty_detections['score']
            
            for i in range(len(boxes)):
                # Extract proper 4x4 covariance matrix
                covariance = self._extract_covariance_4x4(uncertainty_detections, i)
                
                # Create uncertainty data with real values
                score_std = uncertainty_detections.get('score_std', [0.1] * len(boxes))
                agreement = uncertainty_detections.get('agreement', [1.0] * len(boxes))
                
                detection = {
                    'bbox': boxes[i],
                    'score': scores[i],
                    'covariance': covariance,
                    'uncertainty_data': {
                        'method': uncertainty_detections.get('uncertainty_method', 'tta'),
                        'score_std': score_std[i] if i < len(score_std) else 0.1,
                        'agreement': agreement[i] if i < len(agreement) else 1.0
                    }
                }
                detections.append(detection)
        else:
            # Handle list format
            detections = []
            for det in uncertainty_detections:
                detection = {
                    'bbox': det['bbox'],
                    'score': det['confidence'],
                    'covariance': det.get('covariance', np.eye(4) * 1.0),
                    'uncertainty_data': det.get('uncertainty_data', {
                        'method': 'unknown',
                        'score_std': 0.1,
                        'agreement': 1.0
                    })
                }
                detections.append(detection)
        
        # Use ByteTracker update
        tracks = self.bytetracker.update(detections)
        
        # Update tracks with proper uncertainty data
        for track in tracks:
            # Find matching detection to get uncertainty data
            for det in detections:
                if np.allclose(track['bbox'], det['bbox'], atol=1.0):
                    track['uncertainty_data'] = det['uncertainty_data']
                    break
        
        return tracks
