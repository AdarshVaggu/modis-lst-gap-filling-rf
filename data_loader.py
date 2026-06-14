"""
utils/data_loader.py
====================
Load MODIS LST .npy and .tif files for the gap-filling project.

IIT Hyderabad — LST Gap Filling Project 2025
"""

import numpy as np
import os


def load_lst(path: str) -> np.ndarray:
    """Load LST gap dataset. Returns float32 array (T, R, C)."""
    data = np.load(path).astype(np.float32)
    nan_pct = 100 * np.isnan(data).mean()
    print(f"[load_lst] {os.path.basename(path)} -> shape={data.shape}, NaN={nan_pct:.1f}%")
    return data


def load_positions(path: str) -> np.ndarray:
    """Load gap position dicts {band, indices}."""
    pos = np.load(path, allow_pickle=True)
    print(f"[load_positions] {os.path.basename(path)} -> {len(pos)} entries")
    return pos


def load_true_values(path: str) -> np.ndarray:
    """Load ground-truth LST at artificial gap locations."""
    tv = np.load(path, allow_pickle=True)
    print(f"[load_true_values] {os.path.basename(path)} -> {len(tv)} entries")
    return tv


def load_removed_days(path: str) -> np.ndarray:
    """Load indices of completely removed days."""
    rd = np.load(path)
    print(f"[load_removed_days] {os.path.basename(path)} -> {len(rd)} days")
    return rd


def load_gap_dataset(data_dir: str, pct: int):
    """
    Load all 4 files for a given gap percentage level.

    Parameters
    ----------
    data_dir : folder containing .npy files (e.g. 'data/')
    pct      : 10, 20, or 30

    Returns
    -------
    lst, positions, true_values, removed_days
    """
    d = data_dir
    return (
        load_lst(         os.path.join(d, f"LST_gap_{pct}.npy")),
        load_positions(   os.path.join(d, f"positions_{pct}.npy")),
        load_true_values( os.path.join(d, f"true_values_{pct}.npy")),
        load_removed_days(os.path.join(d, f"removed_days_{pct}.npy")),
    )


def dataset_summary(lst: np.ndarray):
    """Print a quick stats summary of the LST array."""
    T, R, C = lst.shape
    print("\n" + "="*40)
    print(f"  Shape         : {T} x {R} x {C}")
    print(f"  Total pixels  : {T*R*C:,}")
    print(f"  Valid pixels  : {(~np.isnan(lst)).sum():,} ({100*(~np.isnan(lst)).mean():.1f}%)")
    print(f"  NaN pixels    : {np.isnan(lst).sum():,} ({100*np.isnan(lst).mean():.1f}%)")
    print(f"  LST min       : {np.nanmin(lst):.2f} C")
    print(f"  LST max       : {np.nanmax(lst):.2f} C")
    print(f"  LST mean      : {np.nanmean(lst):.2f} C")
    print("="*40 + "\n")


if __name__ == "__main__":
    import sys
    pct = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    lst, pos, tv, rd = load_gap_dataset("data/", pct)
    dataset_summary(lst)
    print(f"Sample position[0]: band={pos[0]['band']}, pixels={len(pos[0]['indices'])}")
    print(f"Sample true_val[0] (first 5): {tv[0][:5]}")
