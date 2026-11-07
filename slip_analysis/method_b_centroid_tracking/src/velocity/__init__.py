"""Velocity estimation module with uncertainty propagation."""

from .estimator import VelocityEstimator
from .uncertainty_propagation import calculate_theta_variance_comprehensive

__all__ = ['VelocityEstimator', 'calculate_theta_variance_comprehensive']
