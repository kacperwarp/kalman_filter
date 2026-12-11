from __future__ import annotations

import numpy as np


class KalmanFilter:
    """Linear Kalman filter for a 2D constant-velocity (CV) model. State: [x, y, vx, vy]^T"""

    def __init__(
        self,
        F: np.ndarray,
        H: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        x0: np.ndarray,
        P0: np.ndarray,
    ) -> None:
        self.F = F
        self.H = H
        self.Q = Q
        self.R = R
        self.x = x0.copy()
        self.P = P0.copy()

    def predict(self) -> None:
        """Prediction step: project the state and covariance forward."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray, gate: float | None = None) -> bool:
        """Correction step. gate: chi² threshold (None = no gating). Returns True if the measurement was accepted."""
        S  = self.H @ self.P @ self.H.T + self.R          # innovation covariance
        nu = z - self.H @ self.x                           # innovation

        if gate is not None:
            maha2 = float(nu @ np.linalg.solve(S, nu))    # squared Mahalanobis distance
            if maha2 > gate:
                return False                                # reject outlier

        K  = self.P @ self.H.T @ np.linalg.inv(S)         # Kalman gain
        self.x = self.x + K @ nu
        # Joseph form: (I-KH)P(I-KH)^T + KRK^T is numerically stable and keeps P
        # symmetric and positive definite despite rounding errors.
        I_KH = np.eye(len(self.x)) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return True

    def predict_ahead(self, n: int) -> np.ndarray:
        """Multi-step position prediction n steps ahead. Returns (2,): [x, y]."""
        Fn = np.linalg.matrix_power(self.F, n)
        return (Fn @ self.x)[:2]

    def predict_ahead_with_cov(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Multi-step prediction with covariance propagation.
        Returns (pos (2,), P_pred (4,4)) where P_pred = F^n P (F^n)^T + Q_sum.
        """
        Fn = np.linalg.matrix_power(self.F, n)
        P_pred = Fn @ self.P @ Fn.T
        # Q accumulated over n steps (constant Q)
        Q_sum = sum(
            np.linalg.matrix_power(self.F, i) @ self.Q @ np.linalg.matrix_power(self.F, i).T
            for i in range(n)
        )
        P_pred = P_pred + Q_sum
        return (Fn @ self.x)[:2], P_pred
