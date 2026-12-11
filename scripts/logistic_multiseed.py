"""Fit logistic regression on 1,000 seeds and compare the average fit to the planted values.

Each seed gives a new dataset of 2,000 rows (passed explicitly in the script).
The mean across seeds shows bias: near the planted value means the estimator is
close to unbiased. The sd across seeds is the empirical standard error.

Earlier run at 200 rows: slope mean 1.0284 (sd 0.1457), intercept mean -5.1397
(sd 0.7806). The bias shrank at 2,000 rows. Change n_rows in the script and the
output below no longer applies.

Run from the repo root:
    PYTHONPATH=src python scripts/logistic_multiseed.py

Output from the run (2,000 rows):
    slope:     mean 1.0049 sd 0.0426 planted 1.0
    intercept: mean -5.0237 sd 0.2245 planted -5.0
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from ml_model_audit.synth import (
    PLANTED_LOGIT_INTERCEPT,
    PLANTED_LOGIT_SLOPE,
    generate_binary,
)

N_SEEDS = 1000

slopes = []
intercepts = []

for seed in range(N_SEEDS):
    x, p, y = generate_binary(seed=seed, n_rows=2000)
    X = x.reshape(-1, 1)
    model = LogisticRegression(C=np.inf)
    model.fit(X, y)
    slopes.append(model.coef_[0, 0])
    intercepts.append(model.intercept_[0])

slopes = np.array(slopes)
intercepts = np.array(intercepts)

print(
    "slope:     mean",
    round(slopes.mean(), 4),
    "sd",
    round(slopes.std(ddof=1), 4),
    "planted",
    PLANTED_LOGIT_SLOPE,
)
print(
    "intercept: mean",
    round(intercepts.mean(), 4),
    "sd",
    round(intercepts.std(ddof=1), 4),
    "planted",
    PLANTED_LOGIT_INTERCEPT,
)

# print(model.coef_.shape, model.intercept_.shape)
