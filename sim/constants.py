"""Configuration constants for the Kalman filter simulation app."""

# ── Window ──────────────────────────────────────────────────────────────────────
W          = 1400
H          = 750
TOOLBAR_H  = 90      # top bar: sliders + buttons
LOG_H      = 185     # bottom panel: flight log
MARGIN_X   = 30      # horizontal margin of the plot area
MARGIN_Y   = 14      # vertical margin of the plot area

FPS        = 60

# ── Colors (dark theme) ─────────────────────────────────────────────────────
BG         = ( 12,  14,  22)
TOOLBAR_BG = ( 17,  19,  31)
LOG_BG     = ( 14,  16,  26)
DIV        = ( 42,  46,  68)
C_GRID     = ( 26,  29,  46)

C_TRUE     = (200, 205, 220)   # true trajectory (revealed)
C_TRUE_DIM = ( 35,  39,  55)   # true trajectory (background)
C_MEAS     = ( 65, 125, 255)   # sensor measurements
C_EST      = (255, 150,  40)   # KF estimate
C_PRED     = (255,  65,  65)   # KF prediction
C_FUTURE   = (100, 255, 130)   # true future position (target)
C_DRONE    = (  0, 230, 135)   # drone (current estimate)
C_OUTLIER  = (255, 185,   0)   # outlier measurement marker

C_TEXT     = (195, 200, 215)
C_ACCENT   = ( 75, 165, 255)
C_DIM      = ( 85,  90, 110)
C_GREEN    = ( 80, 220,  90)
C_RED      = (255,  80,  80)

# ── Default simulation parameters ──────────────────────────────────────────────
N           = 100      # number of steps
DT          = 1.0      # time step [s]
SEED        = 42
SIGMA_DEF   = 2.0
Q_DEF       = 0.05
HORIZON_DEF = 10
SPEED_DEF      = 2        # animation steps per second
P_DROPOUT_DEF  = 0.0
P_OUTLIER_DEF  = 0.0

LOG_VISIBLE = 9        # visible log rows

# ── Fixed REAL-mode parameters (TrajAir: 1 unit ≈ 2.5 km) ──────────────────────
SIGMA_REAL = 0.02     # ≈ 50 m ADS-B noise
Q_REAL     = 0.005    # low dynamics: steady aircraft flight

# Slider ranges (lo, hi, format) per mode. TrajAir units are ~2.5 km, so the
# SYNTH ranges would mean 750 m - 20 km of ADS-B noise in REAL mode.
SIGMA_RANGE_SYNTH = (0.3,    8.0,  "{:.1f}")
Q_RANGE_SYNTH     = (0.01,   0.50, "{:.3f}")
SIGMA_RANGE_REAL  = (0.005,  0.2,  "{:.3f}")   # ≈ 12 m … 500 m
Q_RANGE_REAL      = (0.0005, 0.05, "{:.4f}")
