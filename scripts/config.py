"""
config.py
All hyperparameters, paths, and constants in one place.
Changing anything about the pipeline starts here.
"""

import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR        = os.path.join(BASE_DIR, 'data')
SUBMISSIONS_DIR = os.path.join(BASE_DIR, 'submissions')

TRAIN_PATH      = os.path.join(DATA_DIR, 'train.csv')
TEST_PATH       = os.path.join(DATA_DIR, 'test.csv')
SUBMISSION_PATH = os.path.join(SUBMISSIONS_DIR, 'final_submission.csv')

# ── Data constants ────────────────────────────────────────────────────────────
TRAIN_DAY       = 48        # day used for training
VALIDATE_DAY    = 49        # day used for local validation
TARGET_COL      = 'demand'
INDEX_COL       = 'Index'

# ── Feature columns ───────────────────────────────────────────────────────────
CAT_COLS = [
    'geohash',
    'timestamp',
    'RoadType',
    'Weather',
    'LargeVehicles',
    'Landmarks',
    'prefix5',
    'prefix6',
]

NUM_COLS = [
    'NumberofLanes',
    'Temperature',
    'Index',
    'hour',
    'hour_sin',
    'hour_cos',
    'rt_mean',
    'rt_ts_mean',
    'gh_mean',
    'gh_ts_mean',
]

FEATURE_COLS = CAT_COLS + NUM_COLS

# ── Model hyperparameters ─────────────────────────────────────────────────────
# Chosen via systematic experimentation (see docs/experiments.md)
LGBM_PARAMS = {
    'objective':          'regression',
    'metric':             'rmse',
    'learning_rate':      0.03,
    'num_leaves':         128,
    'min_data_in_leaf':   10,
    'feature_fraction':   0.8,
    'bagging_fraction':   0.8,
    'bagging_freq':       5,
    'seed':               42,        # fixed for reproducibility
    'deterministic':      True,      # deterministic mode
    'verbose':            -1,
    'n_jobs':              -1,
}

LGBM_NUM_ROUNDS     = 2000
LGBM_EARLY_STOPPING = 100

# ── Validation notes ──────────────────────────────────────────────────────────
# Local validation: train=day48, validate=day49
# Known gap: local R²~0.84, leaderboard~0.885
# Gap explained in docs/findings.md
# Test-window validation is impossible:
#   train49 and test share 0 common timestamps
KNOWN_LOCAL_R2  = 0.8426
KNOWN_LB_SCORE  = 0.8850