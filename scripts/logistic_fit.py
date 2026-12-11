"""Fit one logistic regression on one synthetic dataset and compare to the planted logit.

Uses the default seed (42) and all 200 rows, with no train/test split. The
fitted values are close to the planted ones but not exact: one sample of 200
rows carries sampling noise. C=np.inf turns off the default penalty.
See logistic_multiseed.py for the spread across seeds.

Run from the repo root:
    PYTHONPATH=src python scripts/logistic_fit.py

Output from the run:
    planted slope: 1.0 fitted: 1.277
    planted intercept: -5.0 fitted: -6.122
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from ml_model_audit.synth import (
    PLANTED_LOGIT_INTERCEPT,
    PLANTED_LOGIT_SLOPE,
    generate_binary,
)

x, p, y = generate_binary()
X = x.reshape(-1, 1)

model = LogisticRegression(C=np.inf)
model.fit(X, y)

print("planted slope:", PLANTED_LOGIT_SLOPE, "fitted:", round(model.coef_[0, 0], 3))
print(
    "planted intercept:",
    PLANTED_LOGIT_INTERCEPT,
    "fitted:",
    round(model.intercept_[0], 3),
)
