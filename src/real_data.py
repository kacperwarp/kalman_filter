"""
Loader for the TrajAir dataset (Carnegie Mellon University).
ADS-B aircraft trajectories recorded around
Pittsburgh-Butler Regional Airport (KBTP), September 2020.

processed_data file format: space-separated, 7 columns, no header:
  frame_id  aircraft_id  x  y  z  vx  vy

x, y coordinates are normalized; 1 unit ≈ 2.5 km.
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np

_DATA_ROOT = Path("data/7days1/processed_data")


def list_trajectories(split: str = "test", min_len: int = 50) -> list[str]:
    """Return a sorted list of trajectory file paths from the train or test split."""
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    paths = sorted(glob.glob(str(_DATA_ROOT / split / "*.txt")))
    if min_len > 0:
        paths = [p for p in paths if _count_rows(p) >= min_len]
    return paths


def load_trajectory(path: str, max_len: int | None = None) -> np.ndarray:
    """
    Load a single TrajAir trajectory.

    Returns an (N, 2) array with columns [x, y] (TrajAir units).
    Optionally truncated to the first max_len steps.
    """
    data = np.loadtxt(path)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    positions = data[:, 2:4].copy()   # x, y columns
    if max_len is not None:
        positions = positions[:max_len]
    return positions


def load_all_trajectories(
    split: str = "test",
    min_len: int = 50,
    max_len: int | None = 500,
) -> list[np.ndarray]:
    """
    Load all trajectories from the given split.

    Returns a list of (N_i, 2) arrays.
    """
    return [load_trajectory(p, max_len=max_len)
            for p in list_trajectories(split, min_len=min_len)]


def compute_velocities(positions: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """
    Estimate velocities with central differences.

    Takes (N, 2) positions, returns (N, 2) velocities [vx, vy].
    One-sided differences at the edges.
    """
    N = len(positions)
    vel = np.zeros_like(positions)
    if N < 2:
        return vel
    # Central differences
    vel[1:-1] = (positions[2:] - positions[:-2]) / (2 * dt)
    # Edges
    vel[0]  = (positions[1]  - positions[0])  / dt
    vel[-1] = (positions[-1] - positions[-2]) / dt
    return vel


def positions_to_states(positions: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """
    Build an (N, 4) state matrix [x, y, vx, vy] from (N, 2) positions.
    Velocities are estimated numerically.
    """
    vel = compute_velocities(positions, dt)
    return np.hstack([positions, vel])


def _count_rows(path: str) -> int:
    data = np.loadtxt(path)
    return len(data) if data.ndim == 2 else 1
