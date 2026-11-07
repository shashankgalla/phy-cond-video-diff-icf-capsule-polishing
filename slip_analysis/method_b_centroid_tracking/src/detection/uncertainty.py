"""
Uncertainty estimation module for YOLO detections.
Supports multiple methods for ablation studies.
"""

import cv2
import numpy as np
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


class UncertaintyEstimator:
    """
    Novel uncertainty estimation for YOLO using Test-Time Augmentation.
    
    Supports multiple uncertainty quantification methods:
    - TTA: Test-Time Augmentation (default, novel method)
    - Heuristic: Simple heuristic-based uncertainty
    - Ensemble: Ensemble-based uncertainty (for ablation)
    """
    
    def __init__(self, model, method='tta', n_augmentations=4):
        """
        Initialize uncertainty estimator.
        
        Args:
            model: YOLO model instance
            method: Uncertainty method ('tta', 'heuristic', 'ensemble')
            n_augmentations: Number of augmentations for TTA
        """
        self.model = model
        self.method = method
        self.n_augmentations = n_augmentations
        
    def apply_augmentation(self, image: np.ndarray, aug_type: str, 
                          bval: float = 1.2, alpha: float = 1.15, 
                          ker: tuple = (3,3), sd: float = 0, noise_sd: float = 8) -> np.ndarray:
        """Apply specific augmentation to image with configurable parameters."""
        if aug_type == 'original':
            return image.copy()
        elif aug_type == 'flip_h':
            return cv2.flip(image, 1)
        elif aug_type == 'brightness':
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            hsv[:,:,2] = np.clip(hsv[:,:,2] * bval, 0, 255)
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        elif aug_type == 'contrast':
            return cv2.convertScaleAbs(image, alpha=alpha, beta=0)
        elif aug_type == 'blur':
            return cv2.GaussianBlur(image, ker, sd)
        elif aug_type == 'noise':
            noise = np.random.normal(0, noise_sd, image.shape).astype(np.uint8)
            return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return image.copy()
    
    def reverse_augmentation_boxes(self, boxes: np.ndarray, aug_type: str, 
                                   img_shape: Tuple[int, int]) -> np.ndarray:
        """Reverse augmentation effects on bounding boxes."""
        if len(boxes) == 0:
            return boxes
        
        height, width = img_shape[:2]
        boxes_corrected = boxes.copy()
        
        if aug_type == 'flip_h':
            # Flip x coordinates
            boxes_corrected[:, [0, 2]] = width - boxes[:, [2, 0]]
        
        return boxes_corrected
    
    def compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """Compute IoU between two boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def cluster_detections(self, all_predictions: List[Dict], 
                          iou_threshold: float = 0.5) -> List[Dict]:
        """Cluster detections from multiple augmentations."""
        if not all_predictions:
            return []
        
        # Collect all detections
        all_boxes = []
        all_confs = []
        all_classes = []
        
        for pred in all_predictions:
            all_boxes.extend(pred['boxes'])
            all_confs.extend(pred['confidences'])
            all_classes.extend(pred['classes'])
        
        if not all_boxes:
            return []
        
        # Group by class
        class_detections = defaultdict(list)
        for i, cls in enumerate(all_classes):
            class_detections[cls].append({
                'box': all_boxes[i],
                'conf': all_confs[i],
                'idx': i
            })
        
        # Cluster within each class
        final_detections = []
        for cls, detections in class_detections.items():
            clusters = []
            used = set()
            
            for i, det in enumerate(detections):
                if i in used:
                    continue
                
                cluster = [det]
                used.add(i)
                
                # Find similar detections
                for j, other_det in enumerate(detections):
                    if j in used or i == j:
                        continue
                    
                    iou = self.compute_iou(det['box'], other_det['box'])
                    if iou > iou_threshold:
                        cluster.append(other_det)
                        used.add(j)
                
                # Need multiple detections for uncertainty (matching notebook exactly)
                if len(cluster) >= 2:
                    clusters.append(cluster)
            
            # Process clusters
            for cluster in clusters:
                boxes = np.array([det['box'] for det in cluster])
                confs = np.array([det['conf'] for det in cluster])
                
                # Compute statistics
                mean_box = np.mean(boxes, axis=0)
                std_box = np.std(boxes, axis=0)
                mean_conf = np.mean(confs)
                std_conf = np.std(confs)
                
                # Create uncertainty estimates
                positional_uncertainty = std_box
                confidence_uncertainty = std_conf
                
                # Create 4x4 covariance matrix (x1, y1, x2, y2)
                cov_matrix = np.diag(positional_uncertainty**2)
                
                final_detections.append({
                    'bbox': mean_box,
                    'confidence': mean_conf,
                    'class': cls,
                    'positional_uncertainty': positional_uncertainty,
                    'confidence_uncertainty': confidence_uncertainty,
                    'covariance': cov_matrix,
                    'n_samples': len(cluster),
                    'agreement': len(cluster) / self.n_augmentations
                })
        
        return final_detections
    
    def estimate_uncertainty(self, image: np.ndarray, 
                           conf_threshold: float = 0.25) -> Dict:
        """
        Estimate uncertainty using the configured method.
        
        Args:
            image: Input image
            conf_threshold: Confidence threshold for detections
            
        Returns:
            Dictionary containing:
                - box_mean: Mean bounding boxes
                - box_cov: Covariance matrices for each detection
                - score: Confidence scores
                - score_std: Confidence uncertainties
                - positional_std: Positional uncertainties
                - cls: Class labels
                - n_samples: Number of samples per detection
                - agreement: Agreement score (TTA only)
                - uncertainty_method: Method used
        """
        if self.method == 'tta':
            return self._tta_uncertainty(image, conf_threshold)
        elif self.method == 'heuristic':
            return self._heuristic_uncertainty(image, conf_threshold)
        else:
            return self._tta_uncertainty(image, conf_threshold)
    
    @staticmethod
    def _extract_boxes(results):
        """Return (xyxy, confs, classes) from a YOLO Results object,
        supporting both axis-aligned boxes and OBB models.

        Returns None if nothing was detected.
        """
        if not results or len(results) == 0:
            return None
        r = results[0]
        src = None
        if getattr(r, "boxes", None) is not None and len(r.boxes) > 0:
            src = r.boxes
        elif getattr(r, "obb", None) is not None and len(r.obb) > 0:
            src = r.obb
        if src is None:
            return None
        xyxy = src.xyxy.cpu().numpy()
        confs = src.conf.cpu().numpy()
        classes = src.cls.cpu().numpy().astype(int)
        return xyxy, confs, classes

    def _tta_uncertainty(self, image: np.ndarray, conf_threshold: float) -> Dict:
        """
        Test-Time Augmentation uncertainty estimation with proper variations.
        
        TTA with 5 augmentation types:
        - original (no augmentation)
        - horizontal flip  
        - brightness ±20% (values: 0.8, 1.2)
        - contrast ±15% (values: 0.85, 1.15)
        - gaussian blur (kernels: (3,3), (5,5), std: 0.5, 1.0)
        """
        augmentation_types = ['original', 'flip_h', 'brightness', 'contrast', 'blur']
        
        # Augmentation parameters matching notebook
        brightness_vals = [0.8, 1.2]  # ±20% brightness variation
        alpha_vals = [0.85, 1.15]     # ±15% contrast variation
        kernels = [(3,3), (5,5)]      # Gaussian blur kernels
        sd_list = [0.5, 1.0]          # Standard deviations for blur
        
        all_predictions = []
        
        for aug_type in augmentation_types[:self.n_augmentations]:
            if aug_type == 'original':
                aug_image = image
                results = self.model(aug_image, conf=conf_threshold, verbose=False)
                ext = self._extract_boxes(results)
                if ext is not None:
                    xyxy, confs, classes = ext
                    all_predictions.append({
                        'boxes': xyxy, 'confidences': confs,
                        'classes': classes, 'augmentation': aug_type,
                    })

            elif aug_type == 'flip_h':
                aug_image = self.apply_augmentation(image, aug_type)
                results = self.model(aug_image, conf=conf_threshold, verbose=False)
                ext = self._extract_boxes(results)
                if ext is not None:
                    xyxy, confs, classes = ext
                    xyxy_corrected = self.reverse_augmentation_boxes(xyxy, aug_type, image.shape)
                    all_predictions.append({
                        'boxes': xyxy_corrected, 'confidences': confs,
                        'classes': classes, 'augmentation': aug_type,
                    })

            elif aug_type == 'brightness':
                for bval in brightness_vals:
                    aug_image = self.apply_augmentation(image, aug_type, bval=bval)
                    results = self.model(aug_image, conf=conf_threshold, verbose=False)
                    ext = self._extract_boxes(results)
                    if ext is not None:
                        xyxy, confs, classes = ext
                        all_predictions.append({
                            'boxes': xyxy, 'confidences': confs,
                            'classes': classes, 'augmentation': aug_type,
                        })

            elif aug_type == 'contrast':
                for alpha in alpha_vals:
                    aug_image = self.apply_augmentation(image, aug_type, alpha=alpha)
                    results = self.model(aug_image, conf=conf_threshold, verbose=False)
                    ext = self._extract_boxes(results)
                    if ext is not None:
                        xyxy, confs, classes = ext
                        all_predictions.append({
                            'boxes': xyxy, 'confidences': confs,
                            'classes': classes, 'augmentation': aug_type,
                        })

            elif aug_type == 'blur':
                for ker in kernels:
                    for sd in sd_list:
                        aug_image = self.apply_augmentation(image, aug_type, ker=ker, sd=sd)
                        results = self.model(aug_image, conf=conf_threshold, verbose=False)
                        ext = self._extract_boxes(results)
                        if ext is not None:
                            xyxy, confs, classes = ext
                            all_predictions.append({
                                'boxes': xyxy, 'confidences': confs,
                                'classes': classes, 'augmentation': aug_type,
                            })
        
        # Cluster and compute uncertainty
        clustered_detections = self.cluster_detections(all_predictions)
        
        # Convert to standard format
        if clustered_detections:
            return {
                'box_mean': np.array([det['bbox'] for det in clustered_detections]),
                'box_cov': np.array([det['covariance'] for det in clustered_detections]),
                'score': np.array([det['confidence'] for det in clustered_detections]),
                'score_std': np.array([det['confidence_uncertainty'] for det in clustered_detections]),
                'positional_std': np.array([det['positional_uncertainty'] for det in clustered_detections]),
                'cls': np.array([det['class'] for det in clustered_detections]),
                'n_samples': np.array([det['n_samples'] for det in clustered_detections]),
                'agreement': np.array([det['agreement'] for det in clustered_detections]),
                'uncertainty_method': 'tta'
            }
        else:
            return {}
    
    def _heuristic_uncertainty(self, image: np.ndarray, conf_threshold: float) -> Dict:
        """Heuristic uncertainty estimation (fallback method for ablation)."""
        results = self.model(image, conf=conf_threshold, verbose=False)
        ext = self._extract_boxes(results)
        if ext is None:
            return {}
        xyxy, confs, classes = ext
        
        # Compute heuristic uncertainty
        widths = xyxy[:, 2] - xyxy[:, 0]
        heights = xyxy[:, 3] - xyxy[:, 1]
        
        # Uncertainty proportional to box size and inversely to confidence
        pos_uncertainty = np.column_stack([
            0.05 * widths,
            0.05 * heights,
            0.05 * widths,
            0.05 * heights
        ])
        
        # Create covariance matrices
        covariances = []
        for i in range(len(xyxy)):
            cov = np.diag(pos_uncertainty[i] ** 2)
            covariances.append(cov)
        
        return {
            'box_mean': xyxy,
            'box_cov': np.array(covariances),
            'score': confs,
            'score_std': np.full_like(confs, 0.1),
            'positional_std': pos_uncertainty,
            'cls': classes,
            'n_samples': np.ones(len(xyxy), dtype=int),
            'agreement': np.ones(len(xyxy)),
            'uncertainty_method': 'heuristic'
        }
