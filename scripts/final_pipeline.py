"""
final_pipeline.py

Single entry point to reproduce the submission.
Leaderboard score: 88.50

Usage:
    python scripts/final_pipeline.py

Output:
    submissions/final_submission.csv
"""
import numpy as np
import random
random.seed(42)
np.random.seed(42)
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import lightgbm as lgb

from config        import (TRAIN_PATH, TEST_PATH, SUBMISSION_PATH,
                            TRAIN_DAY, VALIDATE_DAY, TARGET_COL,
                            CAT_COLS, NUM_COLS, FEATURE_COLS,
                            LGBM_PARAMS, LGBM_NUM_ROUNDS,
                            LGBM_EARLY_STOPPING)
from feature_builder import build_features, validate_features
from train           import train_model, evaluate, get_feature_importance
from inference       import generate_submission


def main():
    print("=" * 60)
    print("Traffic Demand Prediction — Final Pipeline")
    print("Flipkart GridLock 2.0")
    print("=" * 60)

    # ── 1. Load data ──────────────────────────────────────────────
    print("\n[1/5] Loading data...")
    train = pd.read_csv(TRAIN_PATH)
    test  = pd.read_csv(TEST_PATH)

    # Basic assertions
    assert TARGET_COL in train.columns, "demand column missing from train"
    assert 'Index'    in test.columns,  "Index column missing from test"
    assert set(train['day'].unique()).issubset({48, 49}), \
        "Unexpected day values in train"

    train48 = train[train['day'] == TRAIN_DAY].copy()
    train49 = train[train['day'] == VALIDATE_DAY].copy()

    print(f"  train48 rows: {len(train48)}")
    print(f"  train49 rows: {len(train49)}")
    print(f"  test rows:    {len(test)}")

    # ── 2. Build features ─────────────────────────────────────────
    print("\n[2/5] Building features...")
    train48f = build_features(train48, train48, is_train=True)
    train49f = build_features(train49, train48, is_train=False)
    testf    = build_features(test,    train48, is_train=False)

    print("  train48f: ", end=''); validate_features(train48f, FEATURE_COLS)
    print("  train49f: ", end=''); validate_features(train49f, FEATURE_COLS)
    print("  testf:    ", end=''); validate_features(testf,    FEATURE_COLS)

    # ── 3. Prepare matrices ───────────────────────────────────────
    print("\n[3/5] Preparing feature matrices...")
    X_train = train48f[FEATURE_COLS].copy()
    X_val   = train49f[FEATURE_COLS].copy()
    X_test  = testf[FEATURE_COLS].copy()
    y_train = train48[TARGET_COL].values
    y_val   = train49[TARGET_COL].values

    for col in CAT_COLS:
        X_train[col] = X_train[col].astype('category')
        X_val[col]   = X_val[col].astype('category')
        X_test[col]  = X_test[col].astype('category')

    print(f"  X_train: {X_train.shape}")
    print(f"  X_val:   {X_val.shape}")
    print(f"  X_test:  {X_test.shape}")

    # ── 4. Train model ────────────────────────────────────────────
    print("\n[4/5] Training model...")
    print(f"  seed={LGBM_PARAMS['seed']}  "
          f"deterministic={LGBM_PARAMS['deterministic']}")

    model = train_model(
        X_train, y_train,
        X_val,   y_val,
        LGBM_PARAMS,
        LGBM_NUM_ROUNDS,
        LGBM_EARLY_STOPPING,
    )

    _, r2 = evaluate(model, X_val, y_val, train49)
    get_feature_importance(model, FEATURE_COLS)

    print(f"\n  Local validation R²: {r2:.4f}")
    print(f"  Known leaderboard:   0.8850")
    print(f"  Gap documented in:   docs/findings.md")

    # ── 5. Generate submission ────────────────────────────────────
    print("\n[5/5] Generating submission...")
    generate_submission(model, X_test, test, SUBMISSION_PATH)

    print("\n" + "=" * 60)
    print("Pipeline complete.")
    print(f"Submission: {SUBMISSION_PATH}")
    print("=" * 60)


if __name__ == '__main__':
    main()