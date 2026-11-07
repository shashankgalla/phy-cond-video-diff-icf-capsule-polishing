"""
ByteTracker implementation with covariance support.
Based on the ByteTrack algorithm with uncertainty-aware extensions.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Tuple, Dict

from .tracker import Track, TrackState
from .association import (
    compute_association_cost,
    compute_combined_covariance,
    compute_mahalanobis_distance
)


class ByteTracker:
    """ByteTracker implementation with covariance support."""
    
    def __init__(self, track_thresh=0.5, high_thresh=0.6, match_thresh=0.8,
                 low_thresh=0.1, track_buffer=30, association_method='mahalanobis_iou',
                 iou_weight=0.9, mahal_weight=0.1):
        """
        Initialize ByteTracker.
        
        Args:
            track_thresh: Track initialization threshold
            high_thresh: High confidence detection threshold
            match_thresh: Matching threshold for association
            low_thresh: Low confidence detection threshold
            track_buffer: Number of frames to keep lost tracks
            association_method: Method for computing association cost
            iou_weight: Weight for IoU component (default 0.9 = λ_IoU)
            mahal_weight: Weight for Mahalanobis component (default 0.1 = λ_M)
        """
        self.track_thresh = track_thresh
        self.high_thresh = high_thresh
        self.match_thresh = match_thresh
        self.low_thresh = low_thresh
        self.track_buffer = track_buffer
        self.association_method = association_method
        self.iou_weight = iou_weight
        self.mahal_weight = mahal_weight
        
        self.frame_id = 0
        self.tracked_tracks = []
        self.lost_tracks = []
        self.removed_tracks = []
    
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracking with new detections.
        
        Args:
            detections: List of detection dictionaries with keys:
                - bbox: [x1, y1, x2, y2]
                - score: confidence score
                - covariance: 4x4 covariance matrix (optional)
                
        Returns:
            List of active tracks
        """
        self.frame_id += 1
        
        if len(detections) == 0:
            return self._predict_and_clean()
        
        # Separate detections by confidence
        high_detections = [d for d in detections if d['score'] >= self.high_thresh]
        low_detections = [d for d in detections 
                         if self.low_thresh <= d['score'] < self.high_thresh]
        
        # Predict all tracks
        for track in self.tracked_tracks + self.lost_tracks:
            track.predict()
        
        # First association: high confidence detections
        unconfirmed = [t for t in self.tracked_tracks if not t.is_activated]
        tracked = [t for t in self.tracked_tracks if t.is_activated]
        track_pool = tracked + self.lost_tracks
        
        matches, unmatched_tracks, unmatched_detections = self._associate(
            track_pool, high_detections, self.match_thresh)
        
        # Update matched tracks
        for track_idx, det_idx in matches:
            track = track_pool[track_idx]
            detection = high_detections[det_idx]
            track.update(detection['bbox'], detection['score'], 
                        detection.get('covariance'))
        
        # Second association: remaining tracks with low confidence detections
        remaining_tracks = [track_pool[i] for i in unmatched_tracks]
        matches2, unmatched_tracks2, unmatched_low = self._associate(
            remaining_tracks, low_detections, 0.5)
        
        # Update matched tracks from second association
        for track_idx, det_idx in matches2:
            track = remaining_tracks[track_idx]
            detection = low_detections[det_idx]
            track.update(detection['bbox'], detection['score'], 
                        detection.get('covariance'))
        
        # Mark unmatched tracks as lost
        for track_idx in unmatched_tracks2:
            track = remaining_tracks[track_idx]
            track.mark_lost()
        
        # Deal with unconfirmed tracks
        remaining_unmatched_high = [high_detections[i] for i in unmatched_detections]
        matches3, unmatched_unconfirmed, unmatched_high = self._associate(
            unconfirmed, remaining_unmatched_high, 0.7)
        
        # Update unconfirmed tracks
        for track_idx, det_idx in matches3:
            track = unconfirmed[track_idx]
            detection = remaining_unmatched_high[det_idx]
            track.update(detection['bbox'], detection['score'], 
                        detection.get('covariance'))
        
        # Remove unmatched unconfirmed tracks
        for track_idx in unmatched_unconfirmed:
            track = unconfirmed[track_idx]
            track.mark_removed()
        
        # Initialize new tracks from remaining high confidence detections
        remaining_high = [remaining_unmatched_high[i] for i in unmatched_high]
        for detection in remaining_high:
            if detection['score'] >= self.high_thresh:
                new_track = Track(
                    detection['bbox'], 
                    detection['score'], 
                    detection.get('covariance')
                )
                new_track.activate()
                self.tracked_tracks.append(new_track)
        
        # Update track lists
        self._update_track_lists()
        self._remove_old_tracks()
        
        return self._get_output_tracks()
    
    def _associate(self, tracks: List[Track], detections: List[Dict], 
                   thresh: float) -> Tuple[List, List, List]:
        """
        Associate tracks and detections using Direction-Aware Covariance (Mahalanobis-IoU).
        Matches the notebook implementation exactly.
        """
        if len(tracks) == 0 or len(detections) == 0:
            return [], list(range(len(tracks))), list(range(len(detections)))
        
        # Compute Direction-Aware Covariance cost matrix
        cost_matrix = np.zeros((len(tracks), len(detections)))
        
        for i, track in enumerate(tracks):
            for j, detection in enumerate(detections):
                # Standard IoU cost
                iou = self._compute_iou(track.bbox_tlbr, detection['bbox'])
                iou_cost = 1 - iou  # Convert IoU to cost
                
                # Direction-Aware Covariance cost using Mahalanobis distance
                try:
                    # Get covariance matrices
                    track_cov = getattr(track, 'covariance', None)
                    det_cov = detection.get('covariance', None)
                    
                    if track_cov is not None and det_cov is not None:
                        # Ensure both are numpy arrays
                        track_cov = np.array(track_cov)
                        det_cov = np.array(det_cov)
                        
                        # Combine covariances (track prediction + detection uncertainty)
                        combined_cov = compute_combined_covariance(track_cov, det_cov)
                        
                        # Compute Mahalanobis distance between bbox centers
                        mahal_dist = compute_mahalanobis_distance(
                            track.bbox_tlbr, detection['bbox'], combined_cov
                        )
                        
                        # Normalize Mahalanobis distance to cost [0, 1]
                        # Scale by a factor to make it comparable to IoU cost
                        mahal_cost = min(1.0, mahal_dist / 100.0)  # Scale factor: 100
                        
                        # Combine IoU and Mahalanobis costs
                        # Weight: 0.9 for IoU (self.iou_weight), 0.1 for direction-aware covariance (self.mahal_weight)
                        cost_matrix[i, j] = self.iou_weight * iou_cost + self.mahal_weight * mahal_cost
                    else:
                        # Fallback to pure IoU cost if covariance unavailable
                        cost_matrix[i, j] = iou_cost
                        
                except Exception as e:
                    # Fallback to IoU cost on any error
                    cost_matrix[i, j] = iou_cost
        
        # Hungarian assignment
        row_inds, col_inds = linear_sum_assignment(cost_matrix)
        
        # Filter matches by threshold
        matches = []
        unmatched_tracks = list(range(len(tracks)))
        unmatched_dets = list(range(len(detections)))
        
        for row, col in zip(row_inds, col_inds):
            if cost_matrix[row, col] <= (1 - thresh):  # Cost <= (1 - thresh)
                matches.append((row, col))
                unmatched_tracks.remove(row)
                unmatched_dets.remove(col)
        
        return matches, unmatched_tracks, unmatched_dets
    
    def _compute_iou(self, box1, box2):
        """Compute IoU between two bounding boxes."""
        # Convert to numpy arrays
        box1 = np.array(box1)
        box2 = np.array(box2)
        
        # Intersection area
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        
        # Union area
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _predict_and_clean(self):
        """Handle case with no detections."""
        for track in self.tracked_tracks + self.lost_tracks:
            track.predict()
        
        self._update_track_lists()
        self._remove_old_tracks()
        return self._get_output_tracks()
    
    def _update_track_lists(self):
        """Update tracked and lost track lists."""
        # Move lost tracks
        lost = [t for t in self.tracked_tracks if t.state == TrackState.Lost]
        self.lost_tracks.extend(lost)
        
        # Move removed tracks
        removed = [t for t in self.tracked_tracks + self.lost_tracks 
                  if t.state == TrackState.Removed]
        self.removed_tracks.extend(removed)
        
        # Keep only active tracks
        self.tracked_tracks = [t for t in self.tracked_tracks 
                             if t.state == TrackState.Tracked]
        self.lost_tracks = [t for t in self.lost_tracks 
                          if t.state == TrackState.Lost]
    
    def _remove_old_tracks(self):
        """Remove tracks that have been lost too long."""
        self.lost_tracks = [t for t in self.lost_tracks 
                          if t.time_since_update <= self.track_buffer]
        
        for track in self.lost_tracks:
            if track.time_since_update > self.track_buffer:
                track.mark_removed()
        
        self.lost_tracks = [t for t in self.lost_tracks 
                          if t.state == TrackState.Lost]
    
    def _get_output_tracks(self) -> List[Dict]:
        """Get output tracks for current frame."""
        output = []
        for track in self.tracked_tracks:
            if track.is_activated:
                # Extract Kalman filter state covariance (P matrix) for position [cx, cy, w, h]
                kalman_cov = track.kf.P[:4, :4] if hasattr(track, 'kf') and hasattr(track.kf, 'P') else None
                
                output.append({
                    'track_id': track.track_id,
                    'bbox': track.bbox_tlbr.tolist(),
                    'confidence': track.score,
                    'covariance': kalman_cov.flatten().tolist() 
                                 if kalman_cov is not None else None,
                    'uncertainty_data': {
                        'method': 'kalman', 
                        'score_std': 0.1, 
                        'agreement': 0.9
                    },
                    'age': track.age,
                    'hits': track.hits
                })
        return output
