"""
utils/feature_engineering.py
=============================
Extract the 17-feature input vector for every gap pixel.

Feature List
------------
 1  LST_interp        - interpolated LST value at (t, r, c)
 2  sin_DOY           - sin(2*pi*DOY/365), circular seasonal encoding
 3  cos_DOY           - cos(2*pi*DOY/365), circular seasonal encoding
 4  Year              - calendar year (2001, 2002, ... 2025)
 5  spatial_mean_3x3  - mean LST in 3x3 window (immediate neighbourhood)
 6  spatial_mean_5x5  - mean LST in 5x5 window (medium neighbourhood)
 7  spatial_mean_7x7  - mean LST in 7x7 window (extended neighbourhood)
 8  spatial_std_5x5   - std  LST in 5x5 window (local variability)
 9  lag_minus_1       - LST 1 day before
10  lag_plus_1        - LST 1 day after
11  lag_minus_3       - LST 3 days before
12  lag_plus_3        - LST 3 days after
13  lag_minus_7       - LST 7 days before
14  lag_plus_7        - LST 7 days after
15  row               - pixel row index (0-113)
16  col               - pixel column index (0-108)
17  elevation_proxy   - row * 0.5  (terrain elevation proxy)

IIT Hyderabad — LST Gap Filling Project 2025
"""

import numpy as np

FEATURE_NAMES = [
    "LST_interp",
    "sin_DOY", "cos_DOY", "Year",
    "spatial_mean_3x3", "spatial_mean_5x5", "spatial_mean_7x7",
    "spatial_std_5x5",
    "lag_-1", "lag_+1", "lag_-3", "lag_+3", "lag_-7", "lag_+7",
    "row", "col",
    "elevation_proxy",
]
N_FEATURES = 17
LAGS       = [-1, 1, -3, 3, -7, 7]


def extract_features_for_band(
    filled:     np.ndarray,
    indices:    np.ndarray,
    band:       int,
    start_year: int = 2021,
) -> np.ndarray:
    """
    Extract 17 features for N pixels on a specific day.

    Parameters
    ----------
    filled     : (T, R, C) fully gap-filled LST grid
    indices    : (N, 2) array of (row, col) positions
    band       : time index (day number 0-based)
    start_year : year that corresponds to band=0

    Returns
    -------
    X : (N, 17) float32 feature matrix
    """
    T, R, C = filled.shape
    N       = len(indices)
    r_arr   = indices[:, 0]
    c_arr   = indices[:, 1]

    # --- temporal scalars for this band ---
    doy     = band % 365
    sin_doy = np.sin(2 * np.pi * doy / 365)
    cos_doy = np.cos(2 * np.pi * doy / 365)
    year    = float(start_year + band // 365)

    # base LST value (interpolated)
    base = filled[band, r_arr, c_arr].copy()
    base = np.where(np.isnan(base), 0.0, base)

    X = np.zeros((N, N_FEATURES), dtype=np.float32)
    X[:, 0] = base
    X[:, 1] = sin_doy
    X[:, 2] = cos_doy
    X[:, 3] = year

    # --- spatial means at 3 scales ---
    for ki, hw in enumerate([1, 2, 3]):  # half-widths -> 3x3, 5x5, 7x7
        vals = np.array([
            np.nanmean(filled[band,
                               max(0, r - hw): min(R, r + hw + 1),
                               max(0, c - hw): min(C, c + hw + 1)])
            for r, c in indices
        ], dtype=np.float32)
        X[:, 4 + ki] = np.where(np.isnan(vals), base, vals)

    # --- spatial std 5x5 ---
    stds = np.array([
        np.nanstd(filled[band,
                          max(0, r - 2): min(R, r + 3),
                          max(0, c - 2): min(C, c + 3)])
        for r, c in indices
    ], dtype=np.float32)
    X[:, 7] = np.where(np.isnan(stds), 0.0, stds)

    # --- temporal lags ---
    for li, lag in enumerate(LAGS):
        t2 = max(0, min(T - 1, band + lag))
        v  = filled[t2, r_arr, c_arr].copy()
        X[:, 8 + li] = np.where(np.isnan(v), base, v)

    # --- positional ---
    X[:, 14] = r_arr.astype(np.float32)
    X[:, 15] = c_arr.astype(np.float32)
    X[:, 16] = r_arr.astype(np.float32) * 0.5   # elevation proxy

    return X


def build_training_matrix(
    filled:      np.ndarray,
    positions:   np.ndarray,
    true_values: np.ndarray,
    start_year:  int = 2001,
    max_samples: int = 100_000,
) -> tuple:
    """
    Build X_train, y_train from artificial gap pixel locations.

    CRITICAL: Only gap pixels are used as training examples.
    Training on non-gap pixels causes identity mapping (y = X[:,0])
    which produces 0% improvement on the test set.

    Parameters
    ----------
    filled      : (T, R, C) interpolated LST grid
    positions   : array of {band, indices} dicts
    true_values : array of true LST arrays at gap locations
    start_year  : calendar year for band=0
    max_samples : cap on training size (memory / speed)

    Returns
    -------
    X : (N, 17) float32
    y : (N,)    float32
    """
    X_list, y_list = [], []
    collected = 0

    for i, item in enumerate(positions):
        if collected >= max_samples:
            break

        band    = item["band"]
        indices = item["indices"]
        tv      = true_values[i]

        if len(indices) == 0 or len(tv) == 0:
            continue

        Xb    = extract_features_for_band(filled, indices, band, start_year)
        valid = ~np.isnan(tv) & ~np.any(np.isnan(Xb), axis=1)

        if valid.sum() == 0:
            continue

        X_list.append(Xb[valid])
        y_list.append(tv[valid].astype(np.float32))
        collected += valid.sum()

    if not X_list:
        raise ValueError("No valid training samples found.")

    X = np.vstack(X_list)[:max_samples]
    y = np.concatenate(y_list)[:max_samples]
    print(f"[build_training_matrix] X={X.shape}, y={y.shape}")
    return X, y


if __name__ == "__main__":
    print("Feature list (17 features):")
    for i, name in enumerate(FEATURE_NAMES, 1):
        print(f"  {i:2d}. {name}")
