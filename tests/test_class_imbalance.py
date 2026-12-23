import numpy as np
from sklearn.linear_model import LogisticRegression

from ml_model_audit.synth import (
    CLASS_IMBALANCE_LOGIT_INTERCEPT,
    CLASS_IMBALANCE_N_ROWS,
    generate_binary,
)


def make_data():
    x, p, y = generate_binary(
        seed=0,
        n_rows=CLASS_IMBALANCE_N_ROWS,
        logit_intercept=CLASS_IMBALANCE_LOGIT_INTERCEPT,
    )
    return x.reshape(-1, 1), y


def test_class_weights_preserve_ranking():
    X, y = make_data()
    base = LogisticRegression(C=np.inf).fit(X, y)
    weighted = LogisticRegression(C=np.inf, class_weight="balanced").fit(X, y)
    s_base = base.predict_proba(X)[:, 1]
    s_weighted = weighted.predict_proba(X)[:, 1]
    assert np.array_equal(np.argsort(s_base), np.argsort(s_weighted))


def test_class_weights_inflate_probabilities():
    X, y = make_data()
    weighted = LogisticRegression(C=np.inf, class_weight="balanced").fit(X, y)
    assert weighted.predict_proba(X)[:, 1].mean() > 2 * y.mean()
