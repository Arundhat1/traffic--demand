"""
feature_builder.py
All feature engineering logic.

Design decisions:
- All aggregates computed from ref (train48) only
- is_train flag prevents self-leakage when ref == df
- Timestamp normalized to HH:MM for consistency
- Index kept: correlates with hour at r=0.99 (temporal proxy)
- gh_ts_mean zeroed for training rows to prevent target leakage
"""

import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
test  = pd.read_csv('data/test.csv')

def normalize(ts):
    h, m = ts.split(':')
    return f"{int(h):02d}:{int(m):02d}"
def normalize_timestamp(ts_series):
    """Convert any 'H:MM' or 'HH:M' or 'HH:MM' to zero-padded 'HH:MM'."""
    def _norm(ts):
        if pd.isna(ts):
            return ts
        parts = str(ts).split(':')
        if len(parts) != 2:
            return ts
        h = int(parts[0])
        m = int(parts[1])
        return f"{h:02d}:{m:02d}"
    return ts_series.astype(str).apply(_norm)

train['ts_norm'] = train['timestamp'].apply(normalize)
test['ts_norm']  = test['timestamp'].apply(normalize)

# Overlap statistics
train49 = train[train['day'] == 49]
train48 = train[train['day'] == 48]

# (geohash, timestamp) overlap between train49 and test
train49_keys = set(zip(train49['geohash'], train49['ts_norm']))
test_keys    = set(zip(test['geohash'], test['ts_norm']))

overlap = len(train49_keys & test_keys)
print(f"train49 ↔ test (geohash, timestamp) overlap: {overlap} / {len(test_keys)} = {overlap/len(test_keys)*100:.1f}%")

# (geohash, timestamp) overlap between train48 and test
train48_keys = set(zip(train48['geohash'], train48['ts_norm']))
overlap48 = len(train48_keys & test_keys)
print(f"train48 ↔ test overlap: {overlap48} / {len(test_keys)} = {overlap48/len(test_keys)*100:.1f}%")

def build_features(df, ref, is_train=False):
    """
    Build all features for a dataframe.

    Parameters
    ----------
    df       : DataFrame to build features for (train49 or test)
    ref      : Reference DataFrame for computing aggregates (always train48)
    is_train : If True, prevents self-leakage by replacing geohash-level
               aggregates with RoadType-level aggregates.
               Set True only when df == ref (training on day48).

    Returns
    -------
    DataFrame with all feature columns added.

    Leakage Safety
    --------------
    When is_train=True:
        gh_mean    → replaced with rt_mean
        gh_ts_mean → replaced with rt_ts_mean
    This prevents the model from seeing its own target
    through geohash-level aggregates during training.
    """
    df  = df.copy()
    ref = ref.copy()

    # Normalize timestamps
    df['timestamp']  = normalize_timestamp(df['timestamp'])
    ref['timestamp'] = normalize_timestamp(ref['timestamp'])

    # Prefix features — purely derived from geohash string, no leakage
    df['prefix5']  = df['geohash'].str[:5]
    df['prefix6']  = df['geohash'].str[:6]
    ref['prefix5'] = ref['geohash'].str[:5]

    # Timestamp decomposition
    df['hour']     = df['timestamp'].str[:2].astype(int)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # Global fallback
    global_mean = ref[ref['demand'].notna()]['demand'].mean()

    # Aggregate lookups — all from ref only
    rt_mean    = ref.groupby('RoadType')['demand'].mean()
    rt_ts_mean = ref.groupby(
        ['RoadType', 'timestamp'])['demand'].mean()
    gh_mean    = ref.groupby('geohash')['demand'].mean()
    gh_ts_mean = ref.groupby(
        ['geohash', 'timestamp'])['demand'].mean()

    # RoadType mean — safe for all splits
    df['rt_mean'] = df['RoadType'].map(rt_mean).fillna(global_mean)

    # RoadType × timestamp mean — safe for all splits
    df['rt_ts_mean'] = (
        df.set_index(['RoadType', 'timestamp'])
          .index.map(rt_ts_mean)
          .fillna(global_mean)
    )

    # Geohash-level aggregates
    # When is_train=True: use RoadType proxies to prevent self-leakage
    # When is_train=False: use real geohash aggregates from ref
    if is_train:
        df['gh_mean']    = df['rt_mean']
        df['gh_ts_mean'] = df['rt_ts_mean']
    else:
        df['gh_mean'] = (
            df['geohash'].map(gh_mean).fillna(global_mean)
        )
        df['gh_ts_mean'] = (
            df.set_index(['geohash', 'timestamp'])
              .index.map(gh_ts_mean)
              .fillna(global_mean)
        )

    return df


def validate_features(df, feature_cols):
    """
    Assert all expected feature columns exist and have no
    unexpected nulls in critical columns.
    """
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    critical = ['RoadType', 'geohash', 'timestamp']
    for col in critical:
        null_count = df[col].isna().sum()
        if null_count > 0:
            print(f"  WARNING: {col} has {null_count} null values "
                  f"— will fill with global mean in aggregates")

    print(f"  Feature validation passed: "
          f"{len(feature_cols)} columns, {len(df)} rows")

# Distribution comparison
print("\n=== RoadType Distribution (%) ===")
for name, df in [('train48', train48), ('train49', train49), ('test', test)]:
    print(f"{name:8}", df['RoadType'].value_counts(normalize=True).round(3).to_dict())

print("\n=== Timestamp Distribution (top 5) ===")
for name, df in [('train48', train48), ('train49', train49), ('test', test)]:
    print(f"{name:8}", df['ts_norm'].value_counts(normalize=True).head(3).to_dict())
    
# Distribution comparison
print("\n=== RoadType Distribution (%) ===")
for name, df in [('train48', train48), ('train49', train49), ('test', test)]:
    print(f"{name:8}", df['RoadType'].value_counts(normalize=True).round(3).to_dict())

print("\n=== Timestamp Distribution (top 5) ===")
for name, df in [('train48', train48), ('train49', train49), ('test', test)]:
    print(f"{name:8}", df['ts_norm'].value_counts(normalize=True).head(3).to_dict())