"""
inference.py
Generate predictions and save submission file.
"""

import pandas as pd
import numpy as np
import os


def generate_submission(model, X_test, test_df,
                        submission_path, index_col='Index'):
    """
    Generate and save submission CSV.

    Parameters
    ----------
    model           : trained LightGBM model
    X_test          : feature matrix for test set
    test_df         : original test DataFrame (for Index column)
    submission_path : where to save the CSV
    index_col       : name of index column

    Returns
    -------
    submission DataFrame
    """
    predictions = model.predict(X_test)

    # Clip to valid demand range
    predictions = np.clip(predictions, 0, 1)

    submission = pd.DataFrame({
        index_col: test_df[index_col],
        'demand':  predictions,
    })

    os.makedirs(os.path.dirname(submission_path), exist_ok=True)
    submission.to_csv(submission_path, index=False)

    print(f"\nSubmission saved: {submission_path}")
    print(f"Shape: {submission.shape}")
    print(f"Demand stats:")
    print(f"  mean={predictions.mean():.4f}  "
          f"std={predictions.std():.4f}  "
          f"min={predictions.min():.4f}  "
          f"max={predictions.max():.4f}")
    print(f"\nFirst 5 rows:")
    print(submission.head())

    return submission