"""
models/blend.py
===============
Weighted blend of interpolation and RF predictions.

Formula:  LST_final = alpha * LST_interp + (1 - alpha) * LST_RF

Best alpha from validation: 0.4 (40% interpolation + 60% RF)

The blend preserves interpolation's spatial smoothness while gaining
RF's non-linear predictive power. Used in Approach 2 (full dataset).

IIT Hyderabad — LST Gap Filling Project 2025
"""

import numpy as np


def blend_predictions(
    interp_filled: np.ndarray,
    rf_filled:     np.ndarray,
    alpha:         float = 0.4,
) -> np.ndarray:
    """
    Blend interpolation and RF-filled grids.

    Parameters
    ----------
    interp_filled : (T, R, C) interpolation output
    rf_filled     : (T, R, C) RF model output
    alpha         : weight for interpolation (default 0.4)
                    (1-alpha) = weight for RF (default 0.6)

    Returns
    -------
    blended : (T, R, C)
    """
    assert interp_filled.shape == rf_filled.shape, "Shape mismatch"
    blended = alpha * interp_filled + (1.0 - alpha) * rf_filled
    nan_remaining = np.isnan(blended).sum()
    print(f"[blend] alpha={alpha:.1f}*interp + {1-alpha:.1f}*RF | "
          f"NaN remaining: {nan_remaining:,}")
    return blended


def apply_rf_to_grid(
    filled:     np.ndarray,
    rf_model,
    nan_mask:   np.ndarray,
    start_year: int = 2021,
) -> np.ndarray:
    """
    Apply RF model to all NaN positions in an LST grid.

    Parameters
    ----------
    filled     : (T, R, C) interpolation-filled grid (feature source)
    rf_model   : trained RandomForestRegressor
    nan_mask   : (T, R, C) boolean — True where original gaps were
    start_year : year for band=0

    Returns
    -------
    rf_grid : (T, R, C) RF predictions at all gap positions
              (non-gap positions keep interpolation values)
    """
    from utils.feature_engineering import extract_features_for_band

    T, R, C  = filled.shape
    rf_grid  = filled.copy()

    for t in range(T):
        gap_positions = np.argwhere(nan_mask[t])
        if len(gap_positions) == 0:
            continue

        Xb    = extract_features_for_band(filled, gap_positions, t, start_year)
        Xb    = np.nan_to_num(Xb, nan=0.0)
        preds = rf_model.predict(Xb)

        rf_grid[t, gap_positions[:, 0], gap_positions[:, 1]] = preds

    return rf_grid


if __name__ == "__main__":
    # Demo
    T, R, C = 10, 114, 109
    interp = np.random.uniform(23, 33, (T, R, C)).astype(np.float32)
    rf     = np.random.uniform(23, 33, (T, R, C)).astype(np.float32)

    blended = blend_predictions(interp, rf, alpha=0.4)
    print(f"Blended grid shape: {blended.shape}")
    print(f"Sample values (same pixel): "
          f"interp={interp[0,50,50]:.2f} | "
          f"rf={rf[0,50,50]:.2f} | "
          f"blend={blended[0,50,50]:.2f}")
