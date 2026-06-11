# Traffic Demand Prediction — Flipkart GridLock 2.0

## Overview

This repository contains the complete pipeline used for my submission to Flipkart GridLock 2.0.

**Final leaderboard score:** 88.50
**Primary model:** LightGBM Regressor
**Target metric:** R² × 100

The repository is designed for reproducibility: fixed seeds, deterministic training, documented experiments, and a single script to regenerate predictions.

---

# Repository Structure

```
project/
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_investigation.ipynb
│   ├── 03_features.ipynb
│   └── 04_model.ipynb
│
├── scripts/
│   └── final_pipeline.py
│
├── submissions/
│   └── final_submission.csv
│
├── docs/
│   ├── experiments.md
│   └── findings.md
│
├── requirements_final.txt
└── README.md
```

---

# Reproducing the Submission

## 1. Install dependencies

```bash
pip install -r requirements_final.txt
```

## 2. Place data files

Store competition files in:

```text
data/train.csv
data/test.csv
```

## 3. Run pipeline

```bash
python scripts/final_pipeline.py
```

Generated output:

```text
submissions/final_submission.csv
```

---

# Environment

* Python 3.12.10
* Fixed random seed: 42
* Deterministic LightGBM configuration
* Single-thread reproducible execution

---

# Data Split Strategy

Training and validation were intentionally time-based.

| Split  | Usage                  | Rows   |
| ------ | ---------------------- | ------ |
| Day 48 | Training               | 69,427 |
| Day 49 | Validation             | 7,872  |
| Test   | Competition evaluation | 41,778 |

This split was chosen to mimic temporal transfer rather than random sampling.

---

# Model Pipeline

Pipeline summary:

1. Load train/test data
2. Create temporal features
3. Generate aggregate features using training data only
4. Train LightGBM model
5. Predict on test data
6. Export submission file

Core features:

* RoadType
* geohash
* prefix5 / prefix6
* timestamp
* Index
* temperature
* temporal cyclic features
* aggregate demand statistics

---

# Important Modeling Decisions

## Why train only on Day 48?

Experiments showed that including Day 49 in training reduced leaderboard performance.

Observed result:

```text
Day48 only training      → 88.50
Day48 + Day49 training   → 88.35
```

Therefore the final pipeline trains only on Day 48.

---

## Why keep `Index`?

Observations:

* Correlation(Index, demand): -0.019
* Correlation(Index, hour): 0.9885

Removing Index reduced validation performance significantly:

```text
R² drop: 0.8426 → 0.7745
```

This suggests Index acts primarily as a temporal-order proxy rather than direct leakage.

---

# Reproducibility Notes

To improve reproducibility:

* Fixed random seed (42)
* Deterministic LightGBM
* Single-thread training
* Relative file paths only
* Single pipeline entry point
* No manual post-processing steps required

---

# Additional Documentation

See:

* `docs/experiments.md` → experiment log and outcomes
* `docs/findings.md` → key observations and conclusions
* notebooks → step-by-step investigation process

---
