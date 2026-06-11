# Findings and Observations

## 1. RoadType is the strongest predictor

RoadType consistently dominated feature importance rankings and provided strong baseline predictive power.

---

## 2. Temporal information is critical

Index and timestamp-derived features contributed heavily.

Observations:

* Index strongly correlates with hour ordering
* Removing temporal structure significantly reduced performance

---

## 3. Cross-day transfer is difficult

Direct transfer between days is imperfect.

Examples:

* lookup-based methods performed poorly
* training on additional days did not improve leaderboard score

---

## 4. Simpler models generalized better

Attempts involving:

* calibration
* residual modeling
* aggressive interaction engineering
* additional smoothing

generally did not improve final performance.

---

## 5. Validation design matters

Time-based validation provided more realistic estimates than random splitting and was used throughout experimentation.

---

## Final Takeaway

The final solution favored:

* reproducibility
* temporal consistency
* simple, transferable signals
* controlled experimentation

over aggressive optimization.
