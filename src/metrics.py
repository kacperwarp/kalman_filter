"""
Quality metrics for Kalman filter estimation and prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    """Root mean squared error (RMSE) of 2D positions."""
    return float(np.sqrt(np.mean(np.sum((pred - true)**2, axis=1))))


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean absolute error (MAE) of 2D positions (mean Euclidean distance)."""
    return float(np.mean(np.linalg.norm(pred - true, axis=1)))


def sigma_analysis(
    sigmas: list[float],
    N: int,
    dt: float,
    q: float,
    horizon: int,
    seed: int = 42,
    q_filter: float | None = None,
) -> pd.DataFrame:
    """
    RMSE/MAE for different measurement noise levels σ.
    Returns a DataFrame with columns: sigma, rmse_est, mae_est, rmse_pred, mae_pred.
    """
    from .simulation import run_simulation

    rows = []
    for s in sigmas:
        r = run_simulation(N, dt, s, q, horizon, seed, q_filter=q_filter)
        rows.append({
            "sigma":     s,
            "rmse_est":  r["rmse_est"],
            "mae_est":   r["mae_est"],
            "rmse_pred": r["rmse_pred"],
            "mae_pred":  r["mae_pred"],
        })
    return pd.DataFrame(rows)


def horizon_analysis(
    horizons: list[int],
    N: int,
    dt: float,
    sigma: float,
    q: float,
    seed: int = 42,
    q_filter: float | None = None,
) -> pd.DataFrame:
    """
    Estimation and prediction RMSE/MAE for different prediction horizons.

    Returns a DataFrame with columns: horizon, rmse_est, mae_est, rmse_pred, mae_pred.
    """
    from .simulation import run_simulation

    rows = []
    for h in horizons:
        r = run_simulation(N, dt, sigma, q, h, seed, q_filter=q_filter)
        rows.append({
            "horizon":   h,
            "rmse_est":  r["rmse_est"],
            "mae_est":   r["mae_est"],
            "rmse_pred": r["rmse_pred"],
            "mae_pred":  r["mae_pred"],
        })
    return pd.DataFrame(rows)
