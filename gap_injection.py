"""
utils/gap_injection.py
======================
Three gap injection strategies applied to training data (2001-2020)
to create synthetic training examples for the RF model.

Strategy 1 — Random Pixel Dropout   : 5% of valid pixels per day
Strategy 2 — Temporal Block Gaps    : 200 locations x 15 consecutive days
Strategy 3 — Spatial Patch Masking  : 200 random 8x8 pixel patches

IIT Hyderabad — LST Gap Filling Project 2025
"""

import numpy as np
from typing import Tuple, List


# ─────────────────────────────────────────────────────────────────────
# Strategy 1 — Random Pixel Dropout
# ─────────────────────────────────────────────────────────────────────

def random_pixel_dropout(
    lst: np.ndarray,
    rate: float = 0.05,
    seed: int = 42
) -> Tuple[np.ndarray, List[dict]]:
    """
    Randomly mask `rate` fraction of valid pixels per day.

    This simulates thin cloud cover and instrument noise —
    isolated missing pixels scattered across the grid.

    Parameters
    ----------
    lst  : (T, R, C) original LST (may already contain NaN)
    rate : fraction to mask per day (default 5%)
    seed : random seed for reproducibility

    Returns
    -------
    corrupted : (T, R, C) with additional NaN
    positions : list of {band:int, indices:array(N,2)}
    """
    rng       = np.random.default_rng(seed)
    corrupted = lst.copy()
    positions = []
    T, R, C   = lst.shape

    total_masked = 0
    for t in range(T):
        valid_idx = np.argwhere(~np.isnan(corrupted[t]))
        if len(valid_idx) == 0:
            continue
        n_drop = max(1, int(len(valid_idx) * rate))
        chosen = rng.choice(len(valid_idx), size=n_drop, replace=False)
        idx    = valid_idx[chosen]
        corrupted[t, idx[:, 0], idx[:, 1]] = np.nan
        positions.append({"band": t, "indices": idx})
        total_masked += n_drop

    print(f"[random_dropout] Masked {total_masked:,} pixels (rate={rate*100:.0f}%)")
    return corrupted, positions


# ─────────────────────────────────────────────────────────────────────
# Strategy 2 — Temporal Block Gaps
# ─────────────────────────────────────────────────────────────────────

def temporal_block_gaps(
    lst: np.ndarray,
    n_locations: int = 200,
    block_len:   int = 15,
    seed: int = 43
) -> Tuple[np.ndarray, List[dict]]:
    """
    For `n_locations` random pixels, mask `block_len` consecutive days.

    Simulates multi-day monsoon cloud cover events or satellite downtime
    where the same pixel is missing for many consecutive days.

    Parameters
    ----------
    lst         : (T, R, C)
    n_locations : number of pixel locations to target
    block_len   : length of each temporal block (days)

    Returns
    -------
    corrupted, positions
    """
    rng       = np.random.default_rng(seed)
    corrupted = lst.copy()
    T, R, C   = lst.shape
    positions = []
    total_masked = 0

    for _ in range(n_locations):
        r       = rng.integers(0, R)
        c       = rng.integers(0, C)
        t_start = rng.integers(0, max(1, T - block_len))

        for t in range(t_start, min(T, t_start + block_len)):
            if not np.isnan(corrupted[t, r, c]):
                corrupted[t, r, c] = np.nan
                positions.append({"band": t, "indices": np.array([[r, c]])})
                total_masked += 1

    print(f"[temporal_blocks] Masked {total_masked:,} pixel-days "
          f"({n_locations} locations x {block_len} days)")
    return corrupted, positions


# ─────────────────────────────────────────────────────────────────────
# Strategy 3 — Spatial Patch Masking
# ─────────────────────────────────────────────────────────────────────

def spatial_patch_masking(
    lst: np.ndarray,
    n_patches:  int = 200,
    patch_size: int = 8,
    seed: int = 44
) -> Tuple[np.ndarray, List[dict]]:
    """
    Mask `n_patches` contiguous square blocks of size patch_size x patch_size.

    Simulates large cloud shadow patches or thick cloud systems that
    cover a spatial region on a single day.

    Parameters
    ----------
    lst        : (T, R, C)
    n_patches  : number of patches
    patch_size : edge length of square (default 8 -> 8x8 = 64 pixels)

    Returns
    -------
    corrupted, positions
    """
    rng       = np.random.default_rng(seed)
    corrupted = lst.copy()
    T, R, C   = lst.shape
    positions = []
    total_masked = 0

    for _ in range(n_patches):
        t  = rng.integers(0, T)
        r0 = rng.integers(0, max(1, R - patch_size))
        c0 = rng.integers(0, max(1, C - patch_size))

        rs  = np.arange(r0, r0 + patch_size)
        cs  = np.arange(c0, c0 + patch_size)
        rr, cc = np.meshgrid(rs, cs, indexing="ij")
        idx    = np.stack([rr.ravel(), cc.ravel()], axis=1)

        corrupted[t, idx[:, 0], idx[:, 1]] = np.nan
        positions.append({"band": t, "indices": idx})
        total_masked += len(idx)

    print(f"[spatial_patches] Masked {total_masked:,} pixels "
          f"({n_patches} patches x {patch_size}x{patch_size})")
    return corrupted, positions


# ─────────────────────────────────────────────────────────────────────
# Combined — all 3 strategies
# ─────────────────────────────────────────────────────────────────────

def inject_all_gaps(
    lst: np.ndarray,
    dropout_rate:   float = 0.05,
    n_temp_locs:    int   = 200,
    temp_block_len: int   = 15,
    n_patches:      int   = 200,
    patch_size:     int   = 8,
    seed: int = 42
) -> Tuple[np.ndarray, dict]:
    """
    Apply all three gap injection strategies in sequence.

    Returns
    -------
    corrupted     : (T, R, C) with all three gap types applied
    all_positions : dict with keys 'random', 'temporal', 'spatial'
    """
    print("\nApplying gap injection strategies...")
    before = np.isnan(lst).sum()

    c1, p1 = random_pixel_dropout(lst, rate=dropout_rate, seed=seed)
    c2, p2 = temporal_block_gaps(c1, n_locations=n_temp_locs,
                                  block_len=temp_block_len, seed=seed+1)
    c3, p3 = spatial_patch_masking(c2, n_patches=n_patches,
                                    patch_size=patch_size, seed=seed+2)

    after = np.isnan(c3).sum()
    print(f"\nTotal NaN added: {after - before:,} pixels")
    print(f"NaN before: {before:,} | after: {after:,}")

    return c3, {"random": p1, "temporal": p2, "spatial": p3}


if __name__ == "__main__":
    # Demo with synthetic LST
    print("Demo: generating synthetic LST (50 days x 114 x 109)...")
    rng = np.random.default_rng(0)
    lst = rng.uniform(23, 33, (50, 114, 109)).astype(np.float32)
    lst[rng.random(lst.shape) < 0.20] = np.nan   # 20% real cloud gaps

    corrupted, positions = inject_all_gaps(lst)
    print("\nGap injection complete!")
    print("Keys:", list(positions.keys()))
    print("Random positions (first entry):", positions["random"][0])
