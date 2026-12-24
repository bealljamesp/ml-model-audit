import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ml_model_audit.synth import generate_binary


def interval_for_seed(seed, planted_auc, n_rows=200, n_bootstrap=500):
    x, _, y = generate_binary(seed=seed, n_rows=n_rows)
    X = x.reshape(-1, 1)
    rng = np.random.default_rng(seed + 1000)
    slopes, intercepts, aucs = [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y), len(y))
        m = LogisticRegression(C=np.inf).fit(X[idx], y[idx])
        slopes.append(m.coef_[0][0])
        intercepts.append(m.intercept_[0])
        aucs.append(roc_auc_score(y[idx], m.predict_proba(X[idx])[:, 1]))
    return {
        "slope": (np.percentile(slopes, 2.5), np.percentile(slopes, 97.5), 1.0),
        "intercept": (
            np.percentile(intercepts, 2.5),
            np.percentile(intercepts, 97.5),
            -5.0,
        ),
        "AUC": (np.percentile(aucs, 2.5), np.percentile(aucs, 97.5), planted_auc),
    }
