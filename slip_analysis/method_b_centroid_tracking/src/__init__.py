"""
Uncertainty-Aware YOLO Tracking System
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A modular system for object detection, tracking, and velocity estimation
with comprehensive uncertainty quantification and propagation.
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from .detection import UncertaintyEstimator
from .tracking import UncertaintyAwareTracker
from .velocity import VelocityEstimator
