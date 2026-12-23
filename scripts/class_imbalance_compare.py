"""Compare class-imbalance methods over 100 seeds on a rare-event dataset.

Uses generate_binary with 2,000 rows per seed for seeds 0 to 99, logit_intercept -10.45
(about 5% positives), and a 75/25 split with random_state 42. Fits three models on the
training split: plain logistic regression, class_weight balanced, and oversampled positives.
Each model is evaluated at 0.5 and at a threshold set on its training scores to reach 80%
recall. Reports, across seeds, the calibration ratio (mean predicted divided by planted rate)
and precision and recall at each threshold.

Run from the repo root:
    PYTHONPATH=src python scripts/class_imbalance_compare.py

Output from the run:
    base ratio mean: 1.002 sd: 0.092
    base p_05 mean: 0.0 sd: 0.0
    base r_05 mean: 0.0 sd: 0.0
    base p_80 mean: 0.215 sd: 0.047
    base r_80 mean: 0.789 sd: 0.104
    weighted ratio mean: 5.264 sd: 0.461
    weighted p_05 mean: 0.177 sd: 0.035
    weighted r_05 mean: 0.888 sd: 0.072
    weighted p_80 mean: 0.215 sd: 0.047
    weighted r_80 mean: 0.789 sd: 0.104
    resampled ratio mean: 5.244 sd: 0.468
    resampled p_05 mean: 0.178 sd: 0.036
    resampled r_05 mean: 0.889 sd: 0.072
    resampled p_80 mean: 0.215 sd: 0.047
    resampled r_80 mean: 0.789 sd: 0.104
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from ml_model_audit.synth import (
    CLASS_IMBALANCE_LOGIT_INTERCEPT,
    CLASS_IMBALANCE_N_ROWS,
    generate_binary,
)


def threshold_for_recall(y, scores, target=0.8):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    ok = np.where(recall[:-1] >= target)[0]
    return thresholds[ok[-1]]


def make_split(seed):
    x, p, y = generate_binary(
        seed=seed,
        n_rows=CLASS_IMBALANCE_N_ROWS,
        logit_intercept=CLASS_IMBALANCE_LOGIT_INTERCEPT,
    )
    X = x.reshape(-1, 1)
    return train_test_split(X, y, p, test_size=0.25, random_state=42)


def fit_all(seed):
    X_tr, X_te, y_tr, y_te, p_tr, p_te = make_split(seed)

    base = LogisticRegression(C=np.inf).fit(X_tr, y_tr)
    weighted = LogisticRegression(C=np.inf, class_weight="balanced").fit(X_tr, y_tr)

    pos = X_tr[y_tr == 1]
    neg = X_tr[y_tr == 0]
    pos_up = resample(pos, replace=True, n_samples=len(neg), random_state=42)
    X_res = np.vstack([neg, pos_up])
    y_res = np.concatenate([np.zeros(len(neg)), np.ones(len(neg))])
    resampled = LogisticRegression(C=np.inf).fit(X_res, y_res)

    results = {}
    for name, model in [
        ("base", base),
        ("weighted", weighted),
        ("resampled", resampled),
    ]:
        scores_te = model.predict_proba(X_te)[:, 1]
        t80 = threshold_for_recall(y_tr, model.predict_proba(X_tr)[:, 1])
        results[name] = {
            "ratio": scores_te.mean() / p_te.mean(),
            "p_05": precision_score(y_te, scores_te >= 0.5, zero_division=0),
            "r_05": recall_score(y_te, scores_te >= 0.5, zero_division=0),
            "p_80": precision_score(y_te, scores_te >= t80, zero_division=0),
            "r_80": recall_score(y_te, scores_te >= t80, zero_division=0),
        }
    return results


rows = [fit_all(s) for s in range(100)]

for name in ["base", "weighted", "resampled"]:
    for key in ["ratio", "p_05", "r_05", "p_80", "r_80"]:
        vals = np.array([r[name][key] for r in rows], dtype=float)
        print(name, key, "mean:", vals.mean().round(3), "sd:", vals.std().round(3))
