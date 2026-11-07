"""Track class for object tracking."""

import numpy as np
from filterpy.kalman import KalmanFilter
from enum import IntEnum


class TrackState(IntEnum):
    """Track states."""
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class Track:
    """Individual track with Kalman filtering and covariance."""
    count = 0
    
    def __init__(self, bbox, score, covariance=None, feat=None):
        """
        Initialize a track.
        
        Args:
            bbox: Bounding box in tlbr format [x1, y1, x2, y2]
            score: Detection confidence score
            covariance: Detection covariance matrix (4x4)
            feat: Feature vector (optional, for future use)
        """
        # bbox is in tlbr format
        self.track_id = 0
        self.is_activated = False
        self.state = TrackState.New
        self.history = []
        
        self.score = score
        self.start_frame = 0
        self.frame_id = 0
        self.time_since_update = 0
        
        # Convert tlbr to center format for Kalman filter
        self.bbox_tlbr = bbox
        self.bbox_center = self._tlbr_to_center(bbox)
        
        # Store covariance for uncertainty-aware tracking
        self.covariance = covariance if covariance is not None else np.eye(4) * 100
        
        # Initialize Kalman filter
        self.kf = self._init_kalman()
        
        # Track management
        self.tracklet_len = 0
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        
    def _tlbr_to_center(self, bbox):
        """Convert tlbr bbox to center format [cx, cy, w, h]."""
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        return np.array([cx, cy, w, h])
    
    def _center_to_tlbr(self, bbox_center):
        """Convert center format to tlbr."""
        cx, cy, w, h = bbox_center
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return np.array([x1, y1, x2, y2])
    
    def transform_covariance_xyxy_to_center(self, covariance_xyxy):
        """
        Transform covariance matrix from xyxy format to center format.
        
        Transforms from [x1, y1, x2, y2] format to [cx, cy, w, h] format.
        
        Args:
            covariance_xyxy: 4x4 covariance matrix in xyxy format
            
        Returns:
            4x4 covariance matrix in center format
        """
        if covariance_xyxy.shape != (4, 4):
            return np.eye(4) * 10
        
        # Transformation matrix from xyxy to center format
        # cx = (x1 + x2) / 2, cy = (y1 + y2) / 2
        # w = x2 - x1, h = y2 - y1
        T = np.array([
            [0.5, 0,   0.5, 0  ],  # cx = 0.5*x1 + 0.5*x2
            [0,   0.5, 0,   0.5],  # cy = 0.5*y1 + 0.5*y2
            [-1,  0,   1,   0  ],  # w = -x1 + x2
            [0,  -1,   0,   1  ]   # h = -y1 + y2
        ])
        
        # Transform covariance: Cov_center = T @ Cov_xyxy @ T^T
        covariance_center = T @ covariance_xyxy @ T.T
        
        return covariance_center
    
    def _init_kalman(self):
        """Initialize Kalman filter for tracking."""
        kf = KalmanFilter(dim_x=8, dim_z=4)
        
        dt = 1.0  # time step
        
        # State transition matrix (constant velocity model)
        kf.F = np.array([
            [1, 0, 0, 0, dt, 0, 0, 0],
            [0, 1, 0, 0, 0, dt, 0, 0],
            [0, 0, 1, 0, 0, 0, dt, 0],
            [0, 0, 0, 1, 0, 0, 0, dt],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1]
        ])
        
        # Measurement matrix (we observe position and size)
        kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0]
        ])
        
        # Initial state
        kf.x[:4, 0] = self.bbox_center
        kf.x[4:, 0] = 0  # initial velocity is zero
        
        # Process noise
        kf.Q = np.eye(8) * 0.1
        kf.Q[4:, 4:] *= 10  # higher uncertainty in velocity
        
        # Measurement noise (use provided covariance if available)
        if self.covariance is not None:
            kf.R = self.covariance.copy()
        else:
            kf.R = np.eye(4) * 10
        
        # Initial covariance
        kf.P = np.eye(8) * 1000
        kf.P[4:, 4:] *= 1000  # high uncertainty in initial velocity
        
        return kf
    
    def predict(self):
        """Predict next state using Kalman filter."""
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        
        # Update bbox from predicted state
        self.bbox_center = self.kf.x[:4, 0].copy()
        self.bbox_tlbr = self._center_to_tlbr(self.bbox_center)
        
    def update(self, bbox, score, covariance=None):
        """Update track with new detection and transform covariance to center format."""
        # Store original detection (xyxy format)
        self.bbox_tlbr = bbox
        # Convert to center format for Kalman filter
        bbox_center_new = self._tlbr_to_center(bbox)
        self.score = score
        
        # Update measurement noise covariance if provided
        if covariance is not None:
            if covariance.shape == (4, 4):
                # Transform xyxy covariance to center format
                covariance_center = self.transform_covariance_xyxy_to_center(covariance)
                self.kf.R = covariance_center
                self.covariance = covariance_center
            else:
                # Use default if covariance shape is unexpected
                self.kf.R = np.eye(4) * 10
        
        # Kalman update with center format measurement
        measurement = bbox_center_new.reshape(4, 1)
        self.kf.update(measurement)
        
        # Update track state
        self.hits += 1
        self.time_since_update = 0
        
        # Update bbox from filtered state
        self.bbox_center = self.kf.x[:4, 0].copy()
        self.bbox_tlbr = self._center_to_tlbr(self.bbox_center)
        
        if self.state == TrackState.New and self.hits >= 1:
            self.activate()
        elif self.state == TrackState.Lost:
            self.re_activate()
    
    def activate(self):
        """Activate a new track."""
        self.track_id = self.next_id()
        self.state = TrackState.Tracked
        self.is_activated = True
        self.tracklet_len = 0
        
    def re_activate(self):
        """Re-activate a lost track."""
        self.state = TrackState.Tracked
        self.is_activated = True
        
    def mark_lost(self):
        """Mark track as lost."""
        self.state = TrackState.Lost
        
    def mark_removed(self):
        """Mark track as removed."""
        self.state = TrackState.Removed
        self.is_activated = False
        
    @staticmethod
    def next_id():
        """Get next track ID."""
        Track.count += 1
        return Track.count
