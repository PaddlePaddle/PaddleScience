# TC Track Forecasting with GeometryHead + ACI

This release provides a minimal, self-contained implementation for tropical cyclone track forecasting with anisotropic uncertainty modeling via a GeometryHead and online calibration via Adaptive Conformal Inference (ACI).

The workflow covers:
- Deterministic point forecasting (Transformer backbone)
- Geometry-based anisotropic error modeling (elliptical uncertainty)
- Online scale calibration with ACI
- Visualization of probabilistic track ellipses

## Included core files

- `data_processed.csv`
  - Preprocessed dataset containing identifiers (e.g., `storm_id`, `init_time`, `basin`), input features, and multi-horizon truth columns (e.g., `lon`, `lat).
- `models/transformer_track.py`
  - Transformer model definition (`TrackTransformer`) and utilities.
- `models/transformer_estimator.py`
  - Training/inference wrapper (`TransformerTrackEstimator`) for deterministic point forecasts.
  - Implements dateline-aware longitude error wrapping and weighted lon/lat losses.
- `models/uncertainty_modules.py`
  - `GeometryHead` / `GeometryHeadMulti`: Cholesky + `softplus` + determinant normalization (shape matrix with `det=1`).
  - Anisotropic residual score computation.
  - `ConformalScalerACI`: online ACI update of `(alpha_t, q_t)`.
- `models/uncertainty_train_loyo.py`
  - LOYO training script for joint training of a deterministic backbone and GeometryHead, and calibration using ACI on the calibration split.
- `plots/plot_uq_track_ellipses.py`
  - Plotting utility for track + elliptical prediction regions (case figures).

## Environment

Recommended: Python **3.10+**

Common dependencies:
- `numpy`, `pandas`, `matplotlib`
- `torch`

Example:
```bash
pip install numpy pandas matplotlib torch
```

## Data format

The code expects `data_processed.csv` to contain:

### Identifiers / metadata
- `storm_id`
- `init_time` (parseable timestamp)
- `basin`
- `lon`, `lat` (current position)

### Features
Numeric predictors used as input features. (Feature selection logic lives in your full pipeline; this minimal release assumes you provide a feature list in your runner or adapt the scripts accordingly.)

## LOYO protocol (2014–2023)

The training/evaluation uses Leave-One-Year-Out (LOYO):
- **Test**: the held-out year
- **Calibration**: the year immediately preceding the test year
- **Validation**: the year two years preceding the test year
- **Train**: all remaining years

This enforces strict temporal separation and reflects non-stationarity across years.

## Deterministic training (Transformer)

The deterministic point forecaster is implemented in:
- `models/transformer_track.py`
- `models/transformer_estimator.py`

Key implementation details:
- Longitude loss uses dateline-aware wrapping to avoid spurious ~360° errors.
- Lon/lat losses are combined with adaptive weights based on training-set target variability.
- Optional motion regularization is available via `motion_reg_weight`.

## Uncertainty training (GeometryHead) + online calibration (ACI)

The uncertainty components are implemented in:
- `models/uncertainty_modules.py`
- `models/uncertainty_train_loyo.py`

### GeometryHead
GeometryHead predicts a 2×2 **shape matrix** `\tilde{\Sigma}_t` (with `det=1`) from backbone features, enabling **anisotropic and directional** uncertainty.

### ACI
ACI updates a time-varying `alpha_t` and the corresponding threshold `q_t` using a sliding window of recent nonconformity scores, enabling online adaptation under distribution shift.

`uncertainty_train_loyo.py` saves:
- model checkpoint (`*.pt`)
- calibrated `q_h` and `alpha_h` (per horizon)

## Visualization

Use `plots/plot_uq_track_ellipses.py` to generate case-study figures with:
- deterministic track
- true track
- elliptical prediction regions over time


## Citation

If you use ACI:
- Gibbs, Isaac, and Emmanuel Candes. "Adaptive conformal inference under distribution shift." Advances in Neural Information Processing Systems 34 (2021): 1660-1672.
