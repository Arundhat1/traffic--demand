# Experiment Log

This file records major experiments performed during model development.

| Experiment                 | Motivation                 | Result                    | Decision   |
| -------------------------- | -------------------------- | ------------------------- | ---------- |
| RoadType baseline          | Establish lower bound      | Strong signal             | Keep       |
| Geohash + timestamp lookup | Test deterministic mapping | Weak transfer across days | Reject     |
| Remove Index               | Check leakage hypothesis   | Significant drop          | Keep Index |
| CatBoost baseline          | Compare models             | Underperformed LightGBM   | Reject     |
| Full-data retraining       | Use more data              | Lower LB score            | Reject     |
| Hour-level smoothing       | Reduce temporal noise      | Large performance drop    | Reject     |
| Prediction scaling         | Correct underprediction    | Did not transfer          | Reject     |
| Interaction features       | Capture nonlinear effects  | Neutral/negative          | Reject     |
| Residual models            | Improve difficult segments | Negligible gain           | Reject     |
| RoadType weighting         | Improve dominant class     | Minimal impact            | Reject     |

## Key Principle Learned

Repeated experimentation showed that improvements on validation did not always transfer to leaderboard performance.

Therefore:

* prioritize reproducibility
* avoid aggressive feature engineering
* prefer stable signals over complex adjustments
