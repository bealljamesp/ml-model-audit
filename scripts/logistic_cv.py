"""Estimate the model's test performance with 5-fold cross-validation.

Generates one dataset of 2,000 rows (seed 42). Splits it into 5 folds
(stratified, so each fold keeps the share of 1s). Each fold is held out once
as the test set while the model fits on the other four. Prints AUC for each fold, then the mean and sd of AUC and log loss across folds. The sd is how much the score
moves with the split, which a single 75/25 split cannot show.

Run from the repo root:
    PYTHONPATH=src python scripts/logistic_cv.py

Output from the run:
    AUC per fold: [0.9381 0.9454 0.9326 0.9344 0.9389]
    AUC mean: 0.9379 sd: 0.0049
    log loss mean: 0.3192 sd: 0.0124
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate

from ml_model_audit.synth import generate_binary

x, p, y = generate_binary(n_rows=2000)
X = x.reshape(-1, 1)

model = LogisticRegression(C=np.inf)
scores = cross_validate(model, X, y, cv=5, scoring=["roc_auc", "neg_log_loss"])

auc = scores["test_roc_auc"]
log_loss_vals = -scores["test_neg_log_loss"]

print("AUC per fold:", np.round(auc, 4))
print("AUC mean:", round(auc.mean(), 4), "sd:", round(auc.std(ddof=1), 4))
print(
    "log loss mean:",
    round(log_loss_vals.mean(), 4),
    "sd:",
    round(log_loss_vals.std(ddof=1), 4),
)
