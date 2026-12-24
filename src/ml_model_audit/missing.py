import numpy as np
from sklearn.linear_model import LinearRegression

from ml_model_audit.synth import apply_missing, generate_correlated


def complete_case_slopes(seed, mechanism):
    X, y = generate_correlated(seed=seed)
    y_obs = apply_missing(X, y, mechanism, seed=seed + 10_000)
    keep = ~np.isnan(y_obs)
    Xk, yk = X[keep], y_obs[keep]
    model_one = LinearRegression().fit(Xk[:, [0]], yk)
    model_two = LinearRegression().fit(Xk, yk)
    return model_one.coef_[0], model_two.coef_[0]
