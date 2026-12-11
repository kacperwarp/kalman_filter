# Kalman Filter: Aircraft Trajectory Tracking

A linear Kalman filter (2D constant-velocity model) that estimates and predicts aircraft positions from ADS-B data in the TrajAir dataset. Built as a diploma project. It includes an interactive pygame simulation, a sensitivity analysis notebook and unit tests.

## Project structure

```
kalman_filter/
├── src/                  # Kalman filter library
│   ├── kalman.py         # KalmanFilter class
│   ├── model.py          # F, H, Q, R matrices (CV model)
│   ├── simulation.py     # trajectory generation and the main KF loop
│   ├── real_data.py      # TrajAir loader
│   ├── metrics.py        # RMSE, MAE
│   └── viz.py            # plotting functions used by the notebook
├── sim/                  # interactive pygame simulation
│   ├── app.py            # main application loop
│   ├── constants.py      # default parameters, colors
│   ├── ui.py             # sliders, buttons
│   └── renderer.py       # trajectory drawing
├── tests/
│   └── test_kalman.py    # unit tests (pytest)
├── analysis.ipynb        # full analysis notebook
├── start_simulation.py   # simulation entry point
├── data/                 # TrajAir data (download separately, see below)
└── docs/                 # images used in this README
```

## Requirements

Python 3.9+

```bash
pip install -r requirements.txt
```

## TrajAir data

**TrajAir** (Carnegie Mellon University) contains ADS-B trajectories of aircraft around Pittsburgh-Butler Regional Airport (KBTP), recorded in September 2020.

1. Download the archive (choose `7days.zip`):
   https://kilthub.cmu.edu/articles/dataset/TrajAir_A_General_Aviation_Trajectory_Dataset/14866251

2. Extract it and place the `7days1` folder in `data/`:

```
data/
└── 7days1/
    └── processed_data/
        ├── train/
        │   ├── 1.txt
        │   └── ...
        └── test/
            ├── 1.txt
            └── ...
```

Each file holds one aircraft trajectory in this format:
```
frame_id  aircraft_id  x  y  z  vx  vy
```
`x` and `y` are positions in TrajAir units (1 unit ≈ 2.5 km).

The data is only needed for REAL mode and the TrajAir sections of the notebook. SYNTH mode and the tests work without it.

## Interactive simulation

```bash
python start_simulation.py
```

![Interactive simulation, SYNTH mode](docs/sim_synth.png)

*SYNTH mode: the true trajectory, noisy measurements, the KF estimate and a 10-step-ahead prediction compared with its target.*

### Controls

| Key / element | Action |
|---|---|
| `Space` | Start / pause the animation |
| `R` | Reset the simulation and view |
| `M` | Switch between SYNTH and REAL mode |
| `F` | Freeze measurements → resume → clear |
| `←` / `→` | Previous / next track (REAL mode) |
| `H` | Show / hide the log panel |
| Mouse wheel | Zoom the plot |
| Left-click + drag | Pan the plot |
| `Ctrl+C` | Copy the selected log rows |

### Sliders (top toolbar)

| Slider | Description |
|---|---|
| `sigma` | Standard deviation of the measurement noise |
| `q` | Process noise (model dynamics) |
| `horizon` | Prediction horizon (steps) |
| `speed` | Animation speed (steps per second) |
| `drop%` | Probability of a missing measurement (dropout) |
| `spike%` | Probability of a corrupted measurement (outlier) |

In **REAL** mode the sigma and q sliders switch to the ADS-B scale (sigma 0.005–0.2 units ≈ 12–500 m, q 0.0005–0.05) and start at sigma=0.02 (≈ 50 m, the ADS-B precision) and q=0.005. Each mode remembers its own values. In REAL mode sigma adds no noise: it only tells the filter how much to trust the ADS-B positions, and it sets the size of the spike% outliers (8×sigma). drop% and spike% simulate a degraded data link. Because the ADS-B positions themselves serve as ground truth here, the prediction error is the meaningful metric; the estimation error only shows how much the filter lags behind the data.

The status bar shows running error metrics. `RMSE_est`/`MAE_est` compare the estimate with the true position up to the current step. `RMSE_pred`/`MAE_pred` score each prediction against the true position `horizon` steps later. They are computed only for predictions whose target step has already been reached.

## Analysis notebook

```bash
jupyter notebook analysis.ipynb
```

You can also open `analysis.ipynb` in VS Code with the Jupyter extension and use `Run All`.

The notebook covers:
- Sections 1–7: KF sensitivity to σ, q, the prediction horizon, dropout and outliers, plus innovation gating
- Section 8: long-term prediction and a measurement gap on a real TrajAir track
- Section 9: conclusions

Running the notebook saves every figure to `results/` (not tracked in git).

### Selected results

**Measurement gap on a real ADS-B track.** With no measurements for 80 steps the filter runs open-loop and drifts by about 1.75 km, because the CV model extrapolates in a straight line while the aircraft turns. As soon as measurements return, the error drops back to the noise level within a few steps.

![KF during an ADS-B measurement gap](docs/trajair_gap_recovery.png)

**Innovation gating.** With 30% outliers (8×σ), a χ² test on the innovation rejects most of the spikes and lowers the estimation RMSE from 4.65 to 3.60.

![Innovation gating vs no gating](docs/innovation_gating.png)

## Unit tests

```bash
python -m pytest tests/ -v
```

The tests check state prediction, the covariance update (P stays symmetric and positive definite), outlier rejection by gating and filter behaviour during a measurement gap. GitHub Actions runs them on Python 3.10 and 3.13 for every push (Python 3.9 is end-of-life and no longer available on GitHub runners, but the code still runs on it).

## Model

Linear Kalman filter, 2D constant-velocity (CV) model:

```
State:        x = [x, y, vx, vy]^T
Observation:  z = [x_meas, y_meas]^T

Predict:      x̂⁻ = F x̂,    P⁻ = F P F^T + Q
Update:       K   = P⁻ H^T (H P⁻ H^T + R)⁻¹
              x̂   = x̂⁻ + K (z - H x̂⁻)
              P   = (I - KH) P⁻ (I - KH)^T + K R K^T    [Joseph form]
```
