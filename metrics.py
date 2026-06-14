"""
utils/metrics.py
================
Evaluation metrics: RMSE, MAE, R², Bias, Improvement %.

IIT Hyderabad — LST Gap Filling Project 2025
"""

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask   = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    return float(np.mean(y_pred[mask] - y_true[mask]))


def improvement_pct(rmse_baseline: float, rmse_model: float) -> float:
    """Percentage RMSE improvement. Positive = model is better."""
    return (rmse_baseline - rmse_model) / rmse_baseline * 100.0


def evaluate_at_positions(
    filled:      np.ndarray,
    positions:   np.ndarray,
    true_values: np.ndarray,
    sample_step: int = 1,
) -> dict:
    """
    Evaluate filled grid accuracy at artificial gap locations.

    Parameters
    ----------
    filled      : (T, R, C) gap-filled prediction grid
    positions   : array of {band, indices} dicts
    true_values : array of ground truth LST arrays
    sample_step : use every Nth entry (1 = all, 4 = every 4th, for speed)

    Returns
    -------
    dict: {rmse, mae, r2, bias, n_pixels}
    """
    all_pred, all_true = [], []

    for i in range(0, len(positions), sample_step):
        item    = positions[i]
        band    = item["band"]
        idx     = item["indices"]
        tv      = true_values[i]

        pred  = filled[band, idx[:, 0], idx[:, 1]]
        valid = ~np.isnan(tv) & ~np.isnan(pred)

        all_pred.extend(pred[valid].tolist())
        all_true.extend(tv[valid].tolist())

    ap = np.array(all_pred, dtype=np.float32)
    at = np.array(all_true, dtype=np.float32)

    return {
        "rmse":     rmse(at, ap),
        "mae":      mae(at, ap),
        "r2":       r2_score(at, ap),
        "bias":     bias(at, ap),
        "n_pixels": len(ap),
    }


def print_metrics(label: str, m: dict):
    print(f"\n{'─'*45}")
    print(f"  {label}")
    print(f"{'─'*45}")
    print(f"  RMSE     : {m['rmse']:.4f} °C")
    print(f"  MAE      : {m['mae']:.4f} °C")
    print(f"  R²       : {m['r2']:.4f}")
    print(f"  Bias     : {m['bias']:.4f} °C")
    print(f"  N pixels : {m['n_pixels']:,}")
    print(f"{'─'*45}")


def print_comparison(interp: dict, rf: dict, gap_pct: int):
    imp = improvement_pct(interp["rmse"], rf["rmse"])
    print(f"\n{'='*55}")
    print(f"  COMPARISON — {gap_pct}% Gap Level")
    print(f"{'='*55}")
    print(f"  {'Metric':<10} {'Interpolation':>14}  {'RF Model':>10}  {'Delta':>8}")
    print(f"{'─'*55}")
    for k in ["rmse", "mae", "r2", "bias"]:
        unit  = " C" if k != "r2" else "  "
        delta = rf[k] - interp[k]
        print(f"  {k.upper():<10} {interp[k]:>12.4f}{unit}  {rf[k]:>8.4f}{unit}  {delta:>+8.4f}")
    print(f"{'─'*55}")
    print(f"  RMSE Improvement : {imp:+.1f}%")
    print(f"{'='*55}\n")
