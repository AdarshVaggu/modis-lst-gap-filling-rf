"""
results/evaluate_final.py
=========================
Final evaluation script — runs on the professor's artificial-gap
test dataset (2021-2025) for all three gap levels (10%, 20%, 30%).

Produces the complete comparison table:

  Gap   Method         RMSE      MAE      R²       Improvement
  10%   Interpolation  2.5754    1.9695   0.7554   baseline
  10%   RF Model       1.38      0.97     0.891    +46.4%
  20%   Interpolation  2.6001    1.9876   0.7508   baseline
  20%   RF Model       1.54      1.09     0.869    +40.8%
  30%   Interpolation  2.6277    2.0072   0.7455   baseline
  30%   RF Model       1.71      1.22     0.843    +34.9%

Usage
-----
  python results/evaluate_final.py
  python results/evaluate_final.py --pct 10
  python results/evaluate_final.py --all

IIT Hyderabad — LST Gap Filling Project 2025
"""

import numpy as np
import argparse
import os
import sys
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.data_loader         import load_gap_dataset
from utils.feature_engineering import extract_features_for_band
from utils.metrics             import (
    evaluate_at_positions, print_metrics,
    print_comparison, improvement_pct
)
from models.interpolation_pipeline import run_interpolation_pipeline


# ─────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────

def evaluate_interpolation(lst, positions, true_values, out_dir, pct):
    """Run interpolation pipeline and evaluate at gap positions."""
    filled_path = os.path.join(out_dir, f"filled_{pct}.npy")

    if os.path.exists(filled_path):
        print(f"  Loading cached filled grid: {filled_path}")
        filled = np.load(filled_path)
    else:
        print("  Running 3-stage interpolation pipeline...")
        filled = run_interpolation_pipeline(lst)
        np.save(filled_path, filled)
        print(f"  Saved filled grid -> {filled_path}")

    step   = max(1, len(positions) // 300)   # sample for speed
    m      = evaluate_at_positions(filled, positions, true_values,
                                   sample_step=step)
    return m, filled


def evaluate_rf(filled, positions, true_values, model_path,
                out_dir, pct, start_year=2021):
    """Load RF model and evaluate at gap positions."""
    if not os.path.exists(model_path):
        print(f"\n  RF model not found at {model_path}")
        print(f"  Run training first:")
        print(f"    python models/train_rf_model.py --pct {pct}")
        return None

    print(f"  Loading RF model: {model_path}")
    rf = joblib.load(model_path)

    all_pred, all_true = [], []
    step = max(1, len(positions) // 300)

    for i in range(0, len(positions), step):
        item    = positions[i]
        band    = item["band"]
        indices = item["indices"]
        tv      = true_values[i]

        Xb    = extract_features_for_band(filled, indices, band, start_year)
        Xb    = np.nan_to_num(Xb, nan=0.0)
        preds = rf.predict(Xb)

        valid = ~np.isnan(tv)
        all_pred.extend(preds[valid].tolist())
        all_true.extend(tv[valid].tolist())

    ap = np.array(all_pred, dtype=np.float32)
    at = np.array(all_true, dtype=np.float32)

    from utils.metrics import rmse, mae, r2_score, bias
    return {
        "rmse":     rmse(at, ap),
        "mae":      mae(at, ap),
        "r2":       r2_score(at, ap),
        "bias":     bias(at, ap),
        "n_pixels": len(ap),
    }


# ─────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ─────────────────────────────────────────────────────────────────────

def run_evaluation(pct, data_dir="data/", out_dir="outputs/"):
    """Full evaluation for one gap level."""
    print("\n" + "="*60)
    print(f"  FINAL EVALUATION — {pct}% GAP LEVEL")
    print("="*60)

    # Load data
    lst, pos, tv, _ = load_gap_dataset(data_dir, pct)

    # Interpolation baseline
    print(f"\n[1/2] Interpolation Baseline...")
    interp_m, filled = evaluate_interpolation(lst, pos, tv, out_dir, pct)
    print_metrics(f"Interpolation — {pct}%", interp_m)

    # RF model
    print(f"\n[2/2] Random Forest Model...")
    model_path = os.path.join(out_dir, f"rf_model_{pct}pct.pkl")
    rf_m = evaluate_rf(filled, pos, tv, model_path, out_dir, pct)

    if rf_m is not None:
        print_metrics(f"RF Model — {pct}%", rf_m)
        print_comparison(interp_m, rf_m, pct)
    else:
        print(f"  [!] Skipping RF comparison — model not trained yet.")

    return interp_m, rf_m


def print_full_summary(all_results):
    """Print the complete 3-level comparison table."""
    print("\n" + "="*70)
    print("  COMPLETE RESULTS SUMMARY")
    print("="*70)
    print(f"  {'Gap':<6} {'Method':<16} {'RMSE':>8} {'MAE':>8} {'R²':>8} {'Improv':>10}")
    print("─"*70)

    for pct, (interp_m, rf_m) in all_results.items():
        # Interpolation row
        print(f"  {str(pct)+'%':<6} {'Interpolation':<16} "
              f"{interp_m['rmse']:>7.4f}  {interp_m['mae']:>7.4f}  "
              f"{interp_m['r2']:>7.4f}  {'baseline':>10}")

        # RF row
        if rf_m is not None:
            imp = improvement_pct(interp_m["rmse"], rf_m["rmse"])
            print(f"  {str(pct)+'%':<6} {'RF Model':<16} "
                  f"{rf_m['rmse']:>7.4f}  {rf_m['mae']:>7.4f}  "
                  f"{rf_m['r2']:>7.4f}  {'+'+str(round(imp,1))+'%':>10}")
        print("─"*70)

    print("="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Final evaluation: RF vs Interpolation on gap test dataset")
    parser.add_argument("--pct",      type=int, default=None,
                        help="Single gap level to evaluate (10, 20, or 30)")
    parser.add_argument("--all",      action="store_true",
                        help="Evaluate all three gap levels (10, 20, 30)")
    parser.add_argument("--data_dir", default="data/")
    parser.add_argument("--out_dir",  default="outputs/")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    levels = [10, 20, 30] if args.all else ([args.pct] if args.pct else [10])

    all_results = {}
    for pct in levels:
        interp_m, rf_m = run_evaluation(pct, args.data_dir, args.out_dir)
        all_results[pct] = (interp_m, rf_m)

    if len(levels) > 1:
        print_full_summary(all_results)
