import numpy as np
import statsmodels.api as sm

from ml_model_audit.synth import CORR_RHO, generate_correlated


def test_correlated_features_match_rho():
    X, y = generate_correlated()
    sample_rho = np.corrcoef(X[:, 0], X[:, 1])[0, 1]
    assert abs(sample_rho - CORR_RHO) < 0.05


def test_correlated_same_seed_same_data():
    X1, y1 = generate_correlated(seed=42)
    X2, y2 = generate_correlated(seed=42)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)


def test_drop_x2_is_biased_and_combined_matches_sum():
    X, y = generate_correlated()
    z = X.mean(axis=1)
    drop = sm.OLS(y, sm.add_constant(X[:, [0]])).fit().params[1]
    comb = sm.OLS(y, sm.add_constant(z)).fit().params[1]
    assert drop - 2.0 > 0.5
    assert abs(comb - 3.0) < 0.2
