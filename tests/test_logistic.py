import numpy as np
from sklearn.linear_model import LogisticRegression

from ml_model_audit.synth import (
    PLANTED_LOGIT_INTERCEPT,
    PLANTED_LOGIT_SLOPE,
    generate_binary,
)


def test_logistic_recovers_planted_effect_at_large_n():
    x, p, y = generate_binary(n_rows=2000)
    model = LogisticRegression(C=np.inf)
    model.fit(x.reshape(-1, 1), y)
    assert abs(model.coef_[0, 0] - PLANTED_LOGIT_SLOPE) < 0.13
    assert abs(model.intercept_[0] - PLANTED_LOGIT_INTERCEPT) < 0.7
