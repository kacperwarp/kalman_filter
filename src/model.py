"""
Kalman filter model matrices: 2D constant-velocity (CV) model.
"""

import numpy as np


def build_F(dt: float) -> np.ndarray:
    """State transition matrix (constant-velocity model)."""
    return np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1,  0],
        [0, 0, 0,  1],
    ], dtype=float)


def build_H() -> np.ndarray:
    """Observation matrix: the sensor measures position only."""
    return np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ], dtype=float)


def build_Q(q: float) -> np.ndarray:
    """Process noise covariance matrix."""
    return np.eye(4) * q


def build_R(sigma: float) -> np.ndarray:
    """Measurement noise covariance matrix."""
    return np.eye(2) * sigma**2
