"""
Uncertainty propagation methods for velocity estimation.
Supports multiple methods for ablation studies.
"""

import numpy as np
from typing import Callable


def calculate_theta_variance_comprehensive(mu_x: float, sigma_x: float, 
                                          A_px: float, x_center: float) -> float:
    """
    Calculate comprehensive theta variance based on higher-order Taylor expansion.
    
    Mathematical Foundation:
    Var[Θ] = σ²z + μ²z σ²z + σ⁴z - μ⁶z/36 - μ⁴z σ²z/6 - μ²z σ⁴z/4 + O(σ⁶z)
    
    Where z = (x - x_center)/A_px is the normalized coordinate.
    
    Args:
        mu_x: Mean x position (pixels)
        sigma_x: Standard deviation of x position (pixels)
        A_px: Amplitude in pixels
        x_center: Center x position (pixels)
        
    Returns:
        Standard deviation of theta (radians)
    """
    # Normalized position relative to center
    mu_x_norm = mu_x - x_center
    sigma_x_sq = sigma_x**2
    sigma_x_4th = sigma_x**4
    A_px_sq = A_px**2
    A_px_4th = A_px**4
    A_px_6th = A_px**6
    
    # First order term: σ²ₓ/A²_px
    term1 = sigma_x_sq / A_px_sq
    
    # Second order term
    term2 = (mu_x_norm**2 * sigma_x_sq) / A_px_4th
    
    # Fourth order term
    term3 = sigma_x_4th / A_px_4th
    
    # Sixth order correction terms (negative contributions)
    term4 = -(mu_x_norm**6) / (36 * A_px_6th)
    term5 = -(mu_x_norm**4 * sigma_x_sq) / (6 * A_px_6th)
    term6 = -(mu_x_norm**2 * sigma_x_4th) / (4 * A_px_6th)
    
    # Total variance
    var_theta = term1 + term2 + term3 + term4 + term5 + term6
    
    # Ensure variance is positive
    var_theta = max(var_theta, 1e-12)
    
    return np.sqrt(var_theta)


def calculate_theta_variance_first_order(mu_x: float, sigma_x: float, 
                                         A_px: float, x_center: float) -> float:
    """
    Calculate theta variance using first-order approximation (Delta method).
    
    This is a simpler method for ablation comparison.
    
    σ_θ = σ_x / (A_px × sin(θ))
    
    Args:
        mu_x: Mean x position (pixels)
        sigma_x: Standard deviation of x position (pixels)
        A_px: Amplitude in pixels
        x_center: Center x position (pixels)
        
    Returns:
        Standard deviation of theta (radians)
    """
    # Calculate current angle
    cos_theta = np.clip((mu_x - x_center) / A_px, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    
    # Calculate sin(theta)
    sin_theta = max(np.sin(theta), 0.01)  # Avoid division by zero
    
    # First-order approximation
    sigma_theta = sigma_x / (A_px * sin_theta)
    
    return sigma_theta


def calculate_theta_variance_corrected(mu_x: float, sigma_x: float, 
                                      A_px: float, x_center: float) -> float:
    """
    Correct higher-order theta variance calculation with verified formula.
    
    This includes both first-order and second-order corrections.
    
    Args:
        mu_x: Mean x position (pixels)
        sigma_x: Standard deviation of x position (pixels)
        A_px: Amplitude in pixels
        x_center: Center x position (pixels)
        
    Returns:
        Standard deviation of theta (radians)
    """
    # Normalized position
    u = (mu_x - x_center) / A_px
    u = np.clip(u, -0.99, 0.99)  # Avoid singularities
    
    # Key quantities
    sin_theta = np.sqrt(1 - u**2)
    sin_theta_sq = sin_theta**2
    sigma_x_sq = sigma_x**2
    A_px_sq = A_px**2
    
    # First-order term (Delta method)
    term1 = sigma_x_sq / (A_px_sq * sin_theta_sq)
    
    # Second-order correction
    # f''(u) = -u/(1-u²)^(3/2)
    f_double_prime = -u / (sin_theta_sq * sin_theta)
    
    # For normal distribution, E[(X-μ)⁴] = 3σ⁴
    term2_corrected = 0.5 * (f_double_prime**2) * 3 * (sigma_x**4) / (A_px_sq**2)
    
    # Total variance
    var_theta = term1 + term2_corrected
    
    # Ensure positive
    var_theta = max(var_theta, 1e-12)
    
    return np.sqrt(var_theta)


def calculate_theta_variance_monte_carlo(mu_x: float, sigma_x: float, 
                                        A_px: float, x_center: float,
                                        n_samples: int = 1000) -> float:
    """
    Calculate theta variance using Monte Carlo sampling.
    
    This method samples from the position distribution and computes empirical variance.
    Particularly useful near kinematic singularities where analytical methods struggle.
    
    Algorithm:
    1. Sample cx^(k) ~ N(mu_x, σ²_x) for k=1..n_samples
    2. Calculate θ^(k) = arccos((cx^(k) - x_center) / A_px)
    3. Compute empirical variance: σ²_θ = (1/(n_samples-1)) * Σ[θ^(k) - θ̄]²
    
    Args:
        mu_x: Mean x position (pixels)
        sigma_x: Standard deviation of x position (pixels)
        A_px: Amplitude in pixels
        x_center: Center x position (pixels)
        n_samples: Number of Monte Carlo samples (default: 1000)
        
    Returns:
        Standard deviation of theta (radians)
    """
    # Sample cx from normal distribution: cx^(k) ~ N(mu_x, σ²_x)
    np.random.seed(42)  # For reproducible results
    cx_samples = np.random.normal(mu_x, sigma_x, n_samples)
    
    # Calculate theta for each sample: θ^(k) = arccos((cx^(k) - x_center) / A_px)
    cos_theta_samples = np.clip((cx_samples - x_center) / A_px, -1.0, 1.0)
    theta_samples = np.arccos(cos_theta_samples)
    
    # Calculate sample mean: θ̄ = (1/n_samples) * Σ θ^(k)
    theta_mean = np.mean(theta_samples)
    
    # Calculate variance: σ²_θ = (1/(n_samples-1)) * Σ[θ^(k) - θ̄]²
    sigma_theta_squared = np.var(theta_samples, ddof=1)
    sigma_theta = np.sqrt(sigma_theta_squared)
    
    return sigma_theta


def calculate_theta_variance_enhanced(mu_x: float, sigma_x: float, 
                                     A_px: float, x_center: float,
                                     n_samples: int = 1000) -> dict:
    """
    Enhanced theta uncertainty calculation with automatic method switching.
    
    Uses Delta Method for regular regions (|cos(θ)| ≤ 0.95) and 
    Monte Carlo for singular regions (|cos(θ)| > 0.95) where linear approximations fail.
    
    This is the recommended method for production use.
    
    Args:
        mu_x: Mean x position (pixels)
        sigma_x: Standard deviation of x position (pixels)
        A_px: Amplitude in pixels
        x_center: Center x position (pixels)
        n_samples: Number of Monte Carlo samples for singular regions
        
    Returns:
        Dictionary containing:
            - sigma_theta: Angular uncertainty (radians)
            - method_used: 'delta' or 'monte_carlo'
            - cos_theta: Cosine of the angle
            - is_singular: Boolean indicating if near singularity
            - abs_cos_theta: Absolute value of cos(theta)
    """
    # Calculate cos(theta) to determine which method to use
    cos_theta = (mu_x - x_center) / A_px
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    
    abs_cos_theta = abs(cos_theta)
    is_singular = abs_cos_theta > 0.95  # Singularity threshold
    
    if not is_singular:
        # **Delta Method (Regular Regions)**: |cos(θ)| ≤ 0.95
        # Linear approximation is valid in these regions
        
        sin_theta = np.sqrt(1 - cos_theta**2)
        if sin_theta < 1e-10:
            sin_theta = 1e-10
        
        # First-order Taylor expansion: dθ/dx = -1/(A_px * sin(θ))
        derivative = -1.0 / (A_px * sin_theta)
        sigma_theta = abs(derivative) * sigma_x
        method_used = 'delta'
        
    else:
        # **Monte Carlo Sampling (Singular Regions)**: |cos(θ)| > 0.95
        # Near kinematic singularities where linear approximations fail
        sigma_theta = calculate_theta_variance_monte_carlo(
            mu_x, sigma_x, A_px, x_center, n_samples
        )
        method_used = 'monte_carlo'
    
    return {
        'sigma_theta': sigma_theta,
        'method_used': method_used,
        'cos_theta': cos_theta,
        'is_singular': is_singular,
        'abs_cos_theta': abs_cos_theta
    }


def get_theta_variance_method(method: str = 'comprehensive') -> Callable:
    """
    Get theta variance calculation method for ablation studies.
    
    Args:
        method: Method name - options:
            - 'comprehensive': Higher-order Taylor expansion (default)
            - 'first_order': Simple Delta method
            - 'corrected': Corrected second-order expansion
            - 'monte_carlo': Pure Monte Carlo sampling
            - 'enhanced': Automatic switching between Delta and Monte Carlo
        
    Returns:
        Theta variance calculation function
    """
    methods = {
        'comprehensive': calculate_theta_variance_comprehensive,
        'first_order': calculate_theta_variance_first_order,
        'corrected': calculate_theta_variance_corrected,
        'monte_carlo': calculate_theta_variance_monte_carlo,
        'enhanced': lambda mu_x, sigma_x, A_px, x_center: 
            calculate_theta_variance_enhanced(mu_x, sigma_x, A_px, x_center)['sigma_theta']
    }
    
    return methods.get(method, calculate_theta_variance_comprehensive)
