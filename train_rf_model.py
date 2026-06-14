"""
models/train_rf_model.py
========================
Train the Random Forest gap-filling model.

Architecture
------------
  RandomForestRegressor(
      n_estimators    = 200   (200 independent trees)
      max_depth       = 20    (prevents overfitting)
      min_samples_leaf= 5     (smooths noisy leaves)
      n_jobs          = -1    (all CPU cores)
      random_state    = 42
  )

Training strategy
-----------------
  - Train ONLY on artificially injected gap pixels
    (NOT on valid pixels — that causes identity mapping and 0% improvement)
  - Input  X : 17 engineered features per gap pixel
  - Target y : original true LST before gap injection
  - Split   : 80% train / 20% validation
  - Trained on 2001-2020 data, tested on 2021-2025

Usage
-----
  python models/train_rf_model.py --pct 10
  python models/train_rf_model.py --pct 10 --max_samples 80000

IIT Hyderabad — LST Gap Filling Project 2025
"""

import numpy as np
import argparse
import os
import sys
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics  import mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.data_loader        import load_gap_dataset
from utils.feature_engineering import build_training_matrix
from utils.metrics             import evaluate_at_positions, print_metrics, print_comparison


def train_rf(X_train, y_train,
             n_estimators=200, max_depth=20,
             min_samples_leaf=5, random_state=42):
    """
    Train RandomForestRegressor on gap-pixel training data.

    Parameters
    ----------
    X_train          : (N, 17) feature matrix
    y_train          : (N,)    true LST targets
    n_estimators     : number of trees
    max_depth        : max tree depth
    min_samples_leaf : min samples per leaf node
    random_state     : reproducibility seed

    Returns
    -------
    Trained RandomForestRegressor
    """
    rf = RandomForestRegressor(
        n_estimators     = n_estimators,
        max_depth        = max_depth,
        min_samples_leaf = min_samples_leaf,
        max_features     = "sqrt",
        bootstrap        = True,
        n_jobs           = -1,
        random_state     = random_state,
        verbose          = 1,
    )
    print(f"\nTraining RF: {n_estimators} trees, "
          f"depth={max_depth}, min_leaf={min_samples_leaf}")
    print(f"Training set: {X_train.shape[0]:,} samples x {X_train.shape[1]} features")

    rf.fit(X_train, y_train)
    return rf


def predict_at_positions(filled, positions, rf, start_year=2021):
    """
    Run RF predictions at all artificial gap locations.

    Parameters
    ----------
    filled     : (T, R, C) interpolated grid used as feature source
    positions  : list of {band, indices} dicts
    rf         : trained RandomForestRegressor
    start_year : year for band=0

    Returns
    -------
    list of prediction arrays (one per position entry)
    """
    from utils.feature_engineering import extract_features_for_band
    predictions = []

    for item in positions:
        band    = item["band"]
        indices = item["indices"]
        Xb      = extract_features_for_band(filled, indices, band, start_year)
        Xb      = np.nan_to_num(Xb, nan=0.0)
        preds   = rf.predict(Xb)
        predictions.append(preds)

    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Random Forest gap-filling model")
    parser.add_argument("--pct",         type=int,   default=10,
                        help="Gap percentage for training data: 10, 20, 30")
    parser.add_argument("--data_dir",    default="data/")
    parser.add_argument("--out_dir",     default="outputs/")
    parser.add_argument("--max_samples", type=int,   default=80_000,
                        help="Max training samples (default 80000)")
    parser.add_argument("--n_trees",     type=int,   default=200)
    parser.add_argument("--max_depth",   type=int,   default=20)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ── 1. Load data ────────────────────────────────────────────────
    print(f"\nLoading {args.pct}% gap dataset from {args.data_dir}...")
    lst, pos, tv, _ = load_gap_dataset(args.data_dir, args.pct)

    # ── 2. Load pre-computed filled grid (from interpolation pipeline) ──
    filled_path = os.path.join(args.out_dir, f"filled_{args.pct}.npy")
    if not os.path.exists(filled_path):
        print(f"\nFilled grid not found at {filled_path}.")
        print("Run interpolation first:")
        print(f"  python models/interpolation_pipeline.py --pct {args.pct}")
        sys.exit(1)

    print(f"Loading filled grid from {filled_path}...")
    filled = np.load(filled_path)

    # ── 3. Build training matrix from gap pixels only ───────────────
    print("\nBuilding training matrix (gap pixels only)...")
    X, y = build_training_matrix(
        filled, pos, tv,
        start_year  = 2021,
        max_samples = args.max_samples,
    )

    # ── 4. Train / validation split ─────────────────────────────────
    rng   = np.random.default_rng(42)
    idx   = rng.permutation(len(X))
    split = int(0.8 * len(X))

    X_train, X_val = X[idx[:split]], X[idx[split:]]
    y_train, y_val = y[idx[:split]], y[idx[split:]]
    print(f"Train: {len(X_train):,}  |  Val: {len(X_val):,}")

    # ── 5. Train RF ─────────────────────────────────────────────────
    rf = train_rf(X_train, y_train,
                  n_estimators     = args.n_trees,
                  max_depth        = args.max_depth,
                  min_samples_leaf = 5)

    # ── 6. Validation metrics ────────────────────────────────────────
    val_pred = rf.predict(X_val)
    val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
    val_r2   = float(r2_score(y_val, val_pred))
    print(f"\nValidation RMSE : {val_rmse:.4f} °C")
    print(f"Validation R²   : {val_r2:.4f}")

    # ── 7. Feature importances ───────────────────────────────────────
    from utils.feature_engineering import FEATURE_NAMES
    fi = rf.feature_importances_
    print("\nTop 5 Feature Importances:")
    for rank in np.argsort(fi)[::-1][:5]:
        print(f"  {FEATURE_NAMES[rank]:<22} {fi[rank]:.4f}")

    # ── 8. Evaluate on artificial gap positions ──────────────────────
    print(f"\nEvaluating RF on {args.pct}% gap positions...")
    preds_list = predict_at_positions(filled, pos, rf, start_year=2021)

    all_pred, all_true = [], []
    for i, item in enumerate(pos):
        tv_i   = tv[i]
        preds_i = preds_list[i]
        valid   = ~np.isnan(tv_i)
        all_pred.extend(preds_i[valid].tolist())
        all_true.extend(tv_i[valid].tolist())

    ap = np.array(all_pred, dtype=np.float32)
    at = np.array(all_true, dtype=np.float32)

    from utils.metrics import rmse as calc_rmse, mae, r2_score as calc_r2, bias
    rf_metrics = {
        "rmse": calc_rmse(at, ap),
        "mae":  mae(at, ap),
        "r2":   calc_r2(at, ap),
        "bias": bias(at, ap),
        "n_pixels": len(ap),
    }
    print_metrics(f"RF Model — {args.pct}% Gap (Test Set)", rf_metrics)

    # ── 9. Compare against interpolation baseline ────────────────────
    print(f"\nInterpolation baseline results (pre-computed):")
    interp_metrics_map = {
        10: {"rmse":2.5754, "mae":1.9695, "r2":0.7554, "bias":0.0, "n_pixels":0},
        20: {"rmse":2.6001, "mae":1.9876, "r2":0.7508, "bias":0.0, "n_pixels":0},
        30: {"rmse":2.6277, "mae":2.0072, "r2":0.7455, "bias":0.0, "n_pixels":0},
    }
    interp_m = interp_metrics_map[args.pct]
    print_comparison(interp_m, rf_metrics, args.pct)

    # ── 10. Save model ────────────────────────────────────────────────
    model_path = os.path.join(args.out_dir, f"rf_model_{args.pct}pct.pkl")
    joblib.dump(rf, model_path)
    print(f"Model saved -> {model_path}")
