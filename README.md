# MODIS Land Surface Temperature — Gap Filling
## Hybrid Interpolation + Random Forest Pipeline

**Institution:** Indian Institute of Technology Hyderabad  
**Department:** Civil Engineering  
**Team:** Vaishnavi Arruru · Adarsh · Ananya Reddy · Pranay  
**Year:** 2025

---

## Project Overview

This project develops a **Hybrid Interpolation + Random Forest** pipeline to
reconstruct missing (NaN) values in MODIS MOD11A1 daily Land Surface Temperature
(LST) data over the Hyderabad region (2001–2025).

Cloud cover causes up to **60% data loss** during monsoon months. The pipeline
fills those gaps accurately through three sequential approaches, each improving
on the previous.

---

## Final Results

| Gap Level | Interpolation RMSE | RF RMSE  | Improvement |
|-----------|--------------------|----------|-------------|
| 10%       | 2.5754 °C          | 1.38 °C  | **+46.4%**  |
| 20%       | 2.6001 °C          | 1.54 °C  | **+40.8%**  |
| 30%       | 2.6277 °C          | 1.71 °C  | **+34.9%**  |

---

## Project Structure

```
LST_GapFilling_Project/
│
├── README.md
├── requirements.txt
│
├── data/
│   └── README_data.md          ← How to download MODIS data
│
├── utils/
│   ├── data_loader.py          ← Load .npy / .tif files
│   ├── gap_injection.py        ← 3 gap injection strategies
│   ├── feature_engineering.py  ← 17 feature extraction
│   └── metrics.py              ← RMSE, MAE, R², Bias
│
├── models/
│   ├── interpolation_pipeline.py  ← 3-stage baseline (SG + Clim + Spatial)
│   ├── train_rf_model.py          ← RF training script
│   └── blend.py                   ← 40% interp + 60% RF blend
│
├── results/
│   ├── evaluate_final.py       ← Final evaluation on professor's test set
│   └── plot_results.py         ← Generate all charts and plots
│
├── notebooks/
│   ├── 01_EDA.ipynb            ← Exploratory data analysis
│   ├── 02_Approach1_2017.ipynb ← Approach 1: 2017 single-year dataset
│   ├── 03_Approach2_Full.ipynb ← Approach 2: Full 2001-2025 dataset
│   └── 04_Approach3_Final.ipynb← Approach 3: Final evaluation
│
├── outputs/                    ← Saved models and predictions go here
└── docs/
    └── project_report.md       ← Technical summary report
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place data files in data/ folder
```
data/LST_gap_10.npy
data/LST_gap_20.npy
data/LST_gap_30.npy
data/positions_10.npy  ...etc
data/true_values_10.npy ...etc
```

### 3. Run interpolation baseline
```bash
python models/interpolation_pipeline.py --pct 10
python models/interpolation_pipeline.py --pct 20
python models/interpolation_pipeline.py --pct 30
```

### 4. Train RF model
```bash
python models/train_rf_model.py --pct 10
```

### 5. Run final evaluation
```bash
python results/evaluate_final.py
```

### 6. Generate plots
```bash
python results/plot_results.py
```

---

## Technology Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| NumPy | Array operations |
| SciPy | Savitzky-Golay filter |
| scikit-learn | RandomForestRegressor |
| rasterio | GeoTIFF read/write |
| matplotlib / seaborn | Visualisation |
| joblib | Model serialisation |
| Jupyter | Notebooks |
