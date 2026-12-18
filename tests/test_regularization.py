import numpy as np
from sklearn.linear_model import Lasso, Ridge

from ml_model_audit.synth import generate_multi


def test_lasso_zeroes_some_noise_coefficients():
    X, y = generate_multi()
    lasso = Lasso(alpha=0.3).fit(X, y)
    noise_coefs = lasso.coef_[5:]
    assert np.sum(noise_coefs == 0) >= 1


def test_ridge_has_no_exact_zeros():
    X, y = generate_multi()
    ridge = Ridge(alpha=0.3).fit(X, y)
    assert np.all(ridge.coef_ != 0)
