"""
Association cost functions for tracking.
Supports different methods for ablation studies.
"""

import numpy as np
from scipy.linalg import inv
from typing import Tuple


def compute_bbox_center(bbox: np.ndarray) -> np.ndarray:
    """Compute center point of bounding box."""
    return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])


def compute_mahalanobis_distance(bbox1: np.ndarray, bbox2: np.ndarray, 
                                 covariance: np.ndarray) -> float:
    """
    Compute Mahalanobis distance between two bounding box centers.
    
    Args:
        bbox1: First bounding box [x1, y1, x2, y2]
        bbox2: Second bounding box [x1, y1, x2, y2]
        covariance: Covariance matrix (4x4 or 2x2)
        
    Returns:
        Mahalanobis distance
    """
    try:
        center1 = compute_bbox_center(bbox1)
        center2 = compute_bbox_center(bbox2)
        distance_vector = center1 - center2
        
        # Handle different covariance matrix dimensions
        if covariance.shape[0] == 4:  # 4x4 covariance matrix
            # Extract only the center point covariance (first 2x2 block)
            # Transform from [x1, y1, x2, y2] covariance to center covariance
            transform_matrix = np.array([[0.5, 0, 0.5, 0],    # (x1+x2)/2
                                       [0, 0.5, 0, 0.5]])     # (y1+y2)/2
            center_cov = transform_matrix @ covariance @ transform_matrix.T
        elif covariance.shape[0] == 2:  # 2x2 covariance matrix
            center_cov = covariance
        else:
            # Fallback: use identity matrix scaled by diagonal
            center_cov = np.eye(2) * np.mean(np.diag(covariance))
        
        # Regularize covariance matrix to avoid singularity
        regularization = 1e-6
        center_cov += np.eye(center_cov.shape[0]) * regularization
        
        # Compute Mahalanobis distance
        mahal_dist = distance_vector.T @ inv(center_cov) @ distance_vector
        return float(mahal_dist)
        
    except Exception as e:
        # Fallback to Euclidean distance if Mahalanobis fails
        center1 = compute_bbox_center(bbox1)
        center2 = compute_bbox_center(bbox2)
        euclidean_dist = np.linalg.norm(center1 - center2)
        return float(euclidean_dist ** 2)


def compute_combined_covariance(track_cov: np.ndarray, 
                                detection_cov: np.ndarray) -> np.ndarray:
    """
    Combine track and detection covariances.
    
    Args:
        track_cov: Track covariance matrix
        detection_cov: Detection covariance matrix
        
    Returns:
        Combined covariance matrix
    """
    try:
        # Simple addition of covariances (assuming independence)
        combined = track_cov + detection_cov
        return combined
    except:
        # Fallback: use the larger of the two covariances
        if np.trace(track_cov) > np.trace(detection_cov):
            return track_cov
        else:
            return detection_cov


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute IoU between two bounding boxes.
    
    Args:
        box1: First bounding box [x1, y1, x2, y2]
        box2: Second bounding box [x1, y1, x2, y2]
        
    Returns:
        IoU value
    """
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


def compute_association_cost(track_bbox: np.ndarray, det_bbox: np.ndarray,
                            track_cov: np.ndarray, det_cov: np.ndarray,
                            method: str = 'mahalanobis_iou',
                            iou_weight: float = 0.9,
                            mahal_weight: float = 0.1) -> float:
    """
    Compute association cost between track and detection.
    
    Supports multiple methods for ablation studies:
    - 'iou': Pure IoU cost
    - 'mahalanobis_iou': Combined Mahalanobis and IoU (default)
    - 'mahalanobis': Pure Mahalanobis distance
    
    Args:
        track_bbox: Track bounding box
        det_bbox: Detection bounding box
        track_cov: Track covariance matrix
        det_cov: Detection covariance matrix
        method: Association method
        iou_weight: Weight for IoU component
        mahal_weight: Weight for Mahalanobis component
        
    Returns:
        Association cost
    """
    if method == 'iou':
        # Pure IoU cost
        iou = compute_iou(track_bbox, det_bbox)
        return 1 - iou
    
    elif method == 'mahalanobis':
        # Pure Mahalanobis distance cost
        combined_cov = compute_combined_covariance(track_cov, det_cov)
        mahal_dist = compute_mahalanobis_distance(track_bbox, det_bbox, combined_cov)
        return min(1.0, mahal_dist / 100.0)
    
    else:  # 'mahalanobis_iou' (default)
        # Combined Mahalanobis-IoU cost
        iou = compute_iou(track_bbox, det_bbox)
        iou_cost = 1 - iou
        
        combined_cov = compute_combined_covariance(track_cov, det_cov)
        mahal_dist = compute_mahalanobis_distance(track_bbox, det_bbox, combined_cov)
        mahal_cost = min(1.0, mahal_dist / 100.0)
        
        return iou_weight * iou_cost + mahal_weight * mahal_cost
