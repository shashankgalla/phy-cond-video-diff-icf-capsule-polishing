"""Detection module with uncertainty quantification."""

from .uncertainty import UncertaintyEstimator
from .detector import YOLODetector

__all__ = ['UncertaintyEstimator', 'YOLODetector']
