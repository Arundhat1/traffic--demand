"""
train.py
Model training logic.

Validation strategy:
    train  = day48 (69,427 rows)
    valid  = day49 (7,872 rows)

Why day48 only for training:
    - test is 100% day49
    - train day49 shares 0 timestamps with test
    - full-data retraining (day48+49) hurt leaderboard score
    - day48 geohashes overlap test at 98.7%

Known validation gap:
    local R²  ~ 0.84
    leaderboard ~ 0.885
    gap explained in docs/findings.md
"""

import lightgbm as lgb
import pandas as pd
import numpy as np


def train_model(X_train, y_train, X_val, y_val, params,
                num_rounds, early_stopping):
    """
    Train LightGBM model with early stopping.

    Parameters
    ----------
    X_train, y_train : training data
    X_val,   y_val   : validation data (day49)
    params           : LightGBM parameters from config.py
    num_rounds       : maximum boosting rounds
    early_stopping   : patience for early stopping

    Returns
    -------
    trained LightGBM Booster
    """
    dtrain = lgb.Dataset(X_train, label=y_train)
    dval   = lgb.Dataset(X_val,   label=y_val,
                         reference=dtrain)

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_rounds,
        valid_sets=[dval],
        callbacks=[
            lgb.early_stopping(early_stopping, verbose=False),
            lgb.log_evaluation(100),
        ],
    )

    return model


def evaluate(model, X_val, y_val, train49, label='Validation'):
    """
    Evaluate model and print R² overall and per RoadType.
    """
    pred   = model.predict(X_val)
    ss_res = ((y_val - pred) ** 2).sum()
    ss_tot = ((y_val - y_val.mean()) ** 2).sum()
    r2     = max(0, 1 - ss_res / ss_tot)

    print(f"\n{label} R²: {r2:.4f}")
    print(f"Best iteration: {model.best_iteration}")

    print(f"\n{'RoadType':<15} {'n':>6} {'R²':>8} "
          f"{'mean_actual':>13} {'mean_pred':>11}")
    print("-" * 55)

    for rt in ['Highway', 'Residential', 'Street']:
        mask = (train49['RoadType'] == rt).values
        if mask.sum() == 0:
            continue
        a  = y_val[mask]
        p  = pred[mask]
        st = ((a - a.mean()) ** 2).sum()
        sr = ((a - p) ** 2).sum()
        r2_rt = max(0, 1 - sr / st) if st > 0 else 0.0
        print(f"{rt:<15} {mask.sum():>6} {r2_rt:>8.4f} "
              f"{a.mean():>13.4f} {p.mean():>11.4f}")

    return pred, r2


def get_feature_importance(model, feature_cols, top_n=15):
    """Print top feature importances by gain."""
    imp = pd.Series(
        model.feature_importance(importance_type='gain'),
        index=feature_cols
    ).sort_values(ascending=False)

    print(f"\nTop {top_n} Feature Importances (gain):")
    print(f"{'Feature':<22} {'Gain':>10}  Bar")
    print("-" * 50)
    for feat, val in imp.head(top_n).items():
        bar = '█' * int(val / imp.max() * 25)
        print(f"{feat:<22} {val:>10.1f}  {bar}")

    return imp