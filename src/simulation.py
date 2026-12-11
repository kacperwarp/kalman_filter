"""
Trajectory and measurement generation, and the main simulation loop.
"""

from __future__ import annotations

import numpy as np

from .model import build_F, build_H, build_Q, build_R
from .kalman import KalmanFilter


def generate_trajectory(N: int, dt: float, q: float, seed: int = 42) -> np.ndarray:
    """
    Generate a ground-truth trajectory from the CV model
    with small process noise (perturbed dynamics).

    Returns an (N, 4) array: [x, y, vx, vy] for each step.
    """
    rng = np.random.default_rng(seed)
    F = build_F(dt)
    Q = build_Q(q)
    L = np.linalg.cholesky(Q)

    states = np.zeros((N, 4))
    x = np.array([0.0, 0.0, 1.2, 0.5])  # initial state

    for k in range(N):
        states[k] = x
        w = L @ rng.standard_normal(4)
        x = F @ x + w

    return states


def generate_measurements(
    states: np.ndarray,
    sigma: float,
    seed: int = 0,
    p_dropout: float = 0.0,
    p_outlier: float = 0.0,
    outlier_scale: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Add measurement noise to positions, with optional disturbances.

    Returns (measurements, valid_mask, outlier_mask):
      measurements  (N, 2) — noisy measurements (always filled, even for dropped steps)
      valid_mask    (N,)   bool — True when a measurement is available (sensor not silent)
      outlier_mask  (N,)   bool — True when the step has an outlier (large error)
    """
    rng = np.random.default_rng(seed)
    N = len(states)
    H = build_H()
    true_pos = (H @ states.T).T

    noise = rng.standard_normal((N, 2)) * sigma
    measurements = true_pos + noise

    # Outliers: replace the noise with much larger noise
    outlier_mask = np.zeros(N, dtype=bool)
    if p_outlier > 0:
        outlier_mask = rng.random(N) < p_outlier
        big_noise = rng.standard_normal((outlier_mask.sum(), 2)) * sigma * outlier_scale
        measurements[outlier_mask] = true_pos[outlier_mask] + big_noise

    # Dropout: mark steps without a measurement
    valid_mask = np.ones(N, dtype=bool)
    if p_dropout > 0:
        valid_mask = rng.random(N) >= p_dropout

    return measurements, valid_mask, outlier_mask


def run_simulation(
    N: int,
    dt: float,
    sigma: float,
    q: float,
    horizon: int,
    seed: int = 42,
    p_dropout: float = 0.0,
    p_outlier: float = 0.0,
    q_filter: float | None = None,
    gate_threshold: float | None = None,
    freeze_from_step: int | None = None,
    resume_from_step: int | None = None,
) -> dict:
    """One full KF run: generate trajectory and measurements, filter, predict, evaluate."""
    # Local import avoids a circular dependency at module level
    from .metrics import rmse, mae

    q_f = q_filter if q_filter is not None else q   # model mismatch: the filter may use a different Q

    F = build_F(dt)
    H = build_H()
    Q = build_Q(q_f)
    R = build_R(sigma)

    states = generate_trajectory(N, dt, q, seed=seed)
    measurements, valid_mask, outlier_mask = generate_measurements(
        states, sigma, seed=seed + 1,
        p_dropout=p_dropout, p_outlier=p_outlier,
    )

    # vx=vy=0: the filter needs a few observed steps to estimate velocity
    x0 = np.array([measurements[0, 0], measurements[0, 1], 0.0, 0.0])
    P0 = np.diag([sigma**2, sigma**2, 1.0, 1.0])

    kf = KalmanFilter(F, H, Q, R, x0, P0)

    estimates   = np.zeros((N, 4))
    predictions = np.zeros((N, 2))

    for k in range(N):
        kf.predict()
        use_meas = valid_mask[k] and (
            freeze_from_step is None or
            k <= freeze_from_step or
            (resume_from_step is not None and k >= resume_from_step)
        )
        if use_meas:
            kf.update(measurements[k], gate=gate_threshold)
        estimates[k]   = kf.x
        predictions[k] = kf.predict_ahead(horizon)

    true_pos = states[:, :2]
    est_pos  = estimates[:, :2]

    # A prediction made at step k is scored against the true position at k+horizon
    pred_true = states[horizon:, :2]
    pred_est  = predictions[:N - horizon]

    return {
        "states":        states,
        "measurements":  measurements,
        "estimates":     estimates,
        "predictions":   predictions,
        "valid":         valid_mask,
        "outlier_mask":  outlier_mask,
        "rmse_est":      float(rmse(est_pos, true_pos)),
        "mae_est":       float(mae(est_pos, true_pos)),
        "rmse_pred":     float(rmse(pred_est, pred_true)),
        "mae_pred":      float(mae(pred_est, pred_true)),
    }


def run_simulation_on_track(
    true_positions: np.ndarray,
    dt: float,
    sigma: float,
    q: float,
    horizon: int,
    seed: int = 42,
    p_dropout: float = 0.0,
    p_outlier: float = 0.0,
    freeze_from_step: int | None = None,
    resume_from_step: int | None = None,
) -> dict:
    """
    Run the KF on a real trajectory (e.g. from the TrajAir dataset).

    Parameters
    ----------
    true_positions : (N, 2) — true track [x, y]
    Other parameters as in run_simulation().

    Returns the same dict as run_simulation().
    """
    from .metrics import rmse, mae
    from .real_data import positions_to_states

    N = len(true_positions)
    states = positions_to_states(true_positions, dt)   # (N, 4): [x, y, vx, vy]

    F = build_F(dt)
    H = build_H()
    Q = build_Q(q)
    R = build_R(sigma)

    # Measurements are the ADS-B positions as-is (no extra noise).
    # sigma only goes into R: it tells the filter how much to trust the data,
    # without adding artificial noise to positions that were already measured.
    rng = np.random.default_rng(seed + 1)
    measurements = true_positions.astype(float).copy()
    valid_mask   = np.ones(N, dtype=bool)
    outlier_mask = np.zeros(N, dtype=bool)
    if p_dropout > 0:
        valid_mask = rng.random(N) >= p_dropout
    if p_outlier > 0:
        outlier_mask = rng.random(N) < p_outlier
        n_out = int(outlier_mask.sum())
        if n_out:
            big_noise = rng.standard_normal((n_out, 2)) * sigma * 8.0
            measurements[outlier_mask] = true_positions[outlier_mask] + big_noise

    # vx=vy=0: the filter needs a few observed steps to estimate velocity
    x0 = np.array([measurements[0, 0], measurements[0, 1], 0.0, 0.0])
    P0 = np.diag([sigma**2, sigma**2, 1.0, 1.0])

    kf = KalmanFilter(F, H, Q, R, x0, P0)

    estimates   = np.zeros((N, 4))
    predictions = np.zeros((N, 2))

    for k in range(N):
        kf.predict()
        use_meas = valid_mask[k] and (
            freeze_from_step is None or
            k <= freeze_from_step or
            (resume_from_step is not None and k >= resume_from_step)
        )
        if use_meas:
            kf.update(measurements[k])
        estimates[k]   = kf.x
        predictions[k] = kf.predict_ahead(horizon)

    true_pos = states[:, :2]
    est_pos  = estimates[:, :2]
    pred_true = states[horizon:, :2]
    pred_est  = predictions[:N - horizon]

    return {
        "states":       states,
        "measurements": measurements,
        "estimates":    estimates,
        "predictions":  predictions,
        "valid":        valid_mask,
        "outlier_mask": outlier_mask,
        "rmse_est":     float(rmse(est_pos, true_pos)),
        "mae_est":      float(mae(est_pos, true_pos)),
        "rmse_pred":    float(rmse(pred_est, pred_true)),
        "mae_pred":     float(mae(pred_est, pred_true)),
    }
