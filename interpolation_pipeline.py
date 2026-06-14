"""
models/interpolation_pipeline.py
=================================
3-Stage Interpolation Baseline Pipeline

Stage 1 — Savitzky-Golay temporal smoothing (window=31, polyorder=3)
Stage 2 — DOY climatology fill (long-term mean ± 7 days)
Stage 3 — Spatial 3x3 neighbourhood fill (uniform mean)

Results on final test set (2021-2025):
  10% gaps: RMSE = 2.5754 C, MAE = 1.9695 C, R² = 0.7554
  20% gaps: RMSE = 2.6001 C, MAE = 1.9876 C, R² = 0.7508
  30% gaps: RMSE = 2.6277 C, MAE = 2.0072 C, R² = 0.7455

Usage
-----
  python models/interpolation_pipeline.py --pct 10
  python models/interpolation_pipeline.py --pct 20
  python models/interpolation_pipeline.py --pct 30

IIT Hyderabad — LST Gap Filling Project 2025
"""

import numpy as np
import argparse
import os
import sys
from scipy.signal import savgol_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.data_loader  import load_gap_dataset, dataset_summary
from utils.metrics      import evaluate_at_positions, print_metrics


# ─────────────────────────────────────────────────────────────────────
# Stage 1 — Savitzky-Golay Temporal Smoothing
# ─────────────────────────────────────────────────────────────────────

def savitzky_golay_fill(lst: np.ndarray,
                        window:    int = 31,
                        polyorder: int = 3) -> np.ndarray:
    """
    Per-pixel temporal smoothing using Savitzky-Golay filter.

    For each pixel (r, c):
      1. Linearly interpolate the NaN gaps to get a continuous signal
      2. Apply savgol_filter(window=31, polyorder=3) along time axis
      3. Write smoothed values back into originally-NaN positions only

    Why SG? It preserves the seasonal shape of the LST curve (summer
    peak, winter trough) while removing high-frequency noise — unlike
    simple moving average which flattens sharp transitions.
    """
    T, R, C  = lst.shape
    filled   = lst.copy()
    t_axis   = np.arange(T)
    n_filled = 0

    for r in range(R):
        for c in range(C):
            ts         = lst[:, r, c]
            valid_mask = ~np.isnan(ts)
            n_valid    = valid_mask.sum()

            if n_valid < window:
                # Not enough valid points for SG — use linear interp only
                if n_valid >= 2:
                    ts_interp = np.interp(t_axis, t_axis[valid_mask], ts[valid_mask])
                    nan_mask  = ~valid_mask
                    filled[nan_mask, r, c] = ts_interp[nan_mask]
                    n_filled += nan_mask.sum()
                continue

            # Linear pre-fill so SG has continuous input
            ts_interp = np.interp(t_axis, t_axis[valid_mask], ts[valid_mask])

            # Savitzky-Golay smoothing
            ts_smooth = savgol_filter(ts_interp, window_length=window,
                                      polyorder=polyorder)

            # Fill only originally-missing positions
            nan_mask = ~valid_mask
            filled[nan_mask, r, c] = ts_smooth[nan_mask]
            n_filled += nan_mask.sum()

    remaining = np.isnan(filled).sum()
    print(f"  [SG] Filled {n_filled:,} pixels | Remaining NaN: {remaining:,}")
    return filled


# ─────────────────────────────────────────────────────────────────────
# Stage 2 — DOY Climatology Fill
# ─────────────────────────────────────────────────────────────────────

def climatology_fill(filled: np.ndarray,
                     doy_window: int = 7) -> np.ndarray:
    """
    Fill remaining NaN using the long-term DOY mean ± doy_window days.

    For any pixel still missing after Stage 1, look up the multi-year
    average for that calendar day (e.g. July 15 averaged across all
    years). Works well for long cloud streaks (monsoon) where no
    temporal neighbours are available.
    """
    T, R, C = filled.shape
    result  = filled.copy()
    doys    = np.arange(T) % 365

    still_nan = np.isnan(result)
    if still_nan.sum() == 0:
        print(f"  [Clim] No NaN remaining, skipping.")
        return result

    # Build (365, R, C) climatology
    clim = np.full((365, R, C), np.nan, dtype=np.float32)
    for doy in range(365):
        window_doys = [(doy + d) % 365 for d in range(-doy_window, doy_window + 1)]
        mask        = np.isin(doys, window_doys)
        if mask.sum() > 0:
            clim[doy] = np.nanmean(filled[mask], axis=0)

    n_filled = 0
    for t in range(T):
        doy     = doys[t]
        nan_pix = still_nan[t]
        if nan_pix.any():
            vals = clim[doy][nan_pix]
            valid_fill = ~np.isnan(vals)
            positions  = np.where(nan_pix)
            result[t,
                   positions[0][valid_fill],
                   positions[1][valid_fill]] = vals[valid_fill]
            n_filled += valid_fill.sum()

    remaining = np.isnan(result).sum()
    print(f"  [Clim] Filled {n_filled:,} pixels | Remaining NaN: {remaining:,}")
    return result


# ─────────────────────────────────────────────────────────────────────
# Stage 3 — Spatial 3x3 Fill
# ─────────────────────────────────────────────────────────────────────

def spatial_fill(filled: np.ndarray) -> np.ndarray:
    """
    Fill any remaining NaN with 3x3 spatial neighbourhood mean.

    Last resort for isolated persistent gaps. After Stages 1 & 2 very
    few pixels remain — this ensures the output has zero NaN.
    """
    T, R, C  = filled.shape
    result   = filled.copy()
    n_filled = 0

    for t in range(T):
        frame    = result[t].copy()
        nan_mask = np.isnan(frame)
        if not nan_mask.any():
            continue

        for (r, c) in np.argwhere(nan_mask):
            patch = frame[max(0, r-1):min(R, r+2),
                          max(0, c-1):min(C, c+2)]
            if not np.all(np.isnan(patch)):
                result[t, r, c] = np.nanmean(patch)
            else:
                result[t, r, c] = np.nanmean(frame)   # global fallback
            n_filled += 1

    remaining = np.isnan(result).sum()
    print(f"  [Spatial] Filled {n_filled:,} pixels | Remaining NaN: {remaining:,}")
    return result


# ─────────────────────────────────────────────────────────────────────
# Full Pipeline
# ─────────────────────────────────────────────────────────────────────

def run_interpolation_pipeline(
    lst: np.ndarray,
    sg_window:   int = 31,
    sg_poly:     int = 3,
    doy_window:  int = 7,
) -> np.ndarray:
    """
    Run complete 3-stage interpolation pipeline on an LST array.

    Parameters
    ----------
    lst         : (T, R, C) with NaN gaps
    sg_window   : Savitzky-Golay window (must be odd)
    sg_poly     : Savitzky-Golay polynomial order
    doy_window  : ± days for climatology fill

    Returns
    -------
    filled : (T, R, C) with NaN count = 0
    """
    print("\n" + "="*50)
    print("  3-STAGE INTERPOLATION PIPELINE")
    print(f"  Input NaN: {np.isnan(lst).sum():,} ({100*np.isnan(lst).mean():.1f}%)")
    print("="*50)

    print("\nStage 1: Savitzky-Golay temporal smoothing...")
    filled = savitzky_golay_fill(lst, window=sg_window, polyorder=sg_poly)

    print("\nStage 2: DOY Climatology fill (±7 days)...")
    filled = climatology_fill(filled, doy_window=doy_window)

    print("\nStage 3: Spatial 3x3 fill...")
    filled = spatial_fill(filled)

    print(f"\n  Pipeline complete. Final NaN: {np.isnan(filled).sum()}")
    return filled


# ─────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run 3-stage interpolation baseline on LST gap dataset")
    parser.add_argument("--pct",      type=int, default=10,
                        help="Gap percentage: 10, 20, or 30")
    parser.add_argument("--data_dir", default="data/",
                        help="Folder containing .npy files")
    parser.add_argument("--out_dir",  default="outputs/",
                        help="Folder to save filled grid")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"\nLoading {args.pct}% gap dataset...")
    lst, pos, tv, _ = load_gap_dataset(args.data_dir, args.pct)
    dataset_summary(lst)

    # Run pipeline
    filled = run_interpolation_pipeline(lst)

    # Save
    out_path = os.path.join(args.out_dir, f"filled_{args.pct}.npy")
    np.save(out_path, filled)
    print(f"\nSaved filled grid -> {out_path}")

    # Evaluate
    print("\nEvaluating interpolation baseline...")
    m = evaluate_at_positions(filled, pos, tv, sample_step=1)
    print_metrics(f"Interpolation Baseline — {args.pct}% Gap", m)
