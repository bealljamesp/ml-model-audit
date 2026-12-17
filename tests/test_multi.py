import numpy as np

from ml_model_audit.synth import PLANTED_MULTI_COEFS, generate_multi


# test the shape of the generated multi-feature dataset
def test_multi_shape():
    X, y = generate_multi()
    assert X.shape == (200, 10)  # confirm 5 real and 5 noise features are 10 columns
    assert y.shape == (200,)  # confirm the target vector has 200 elements
    assert np.all(np.isfinite(X))  # ensure all values are finite
    assert np.all(np.isfinite(y))  # ensure all values are finite


# reproducibility test: same seed should generate the same data
def test_multi_same_seed_same_data():
    X1, y1 = generate_multi(seed=42)
    X2, y2 = generate_multi(seed=42)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)


# test that the generated data allows recovery of the planted coefficients
def test_multi_recovers_planted_coefficients():
    X, y = generate_multi()
    X_full = np.column_stack(
        [np.ones(len(y)), X]
    )  # add intercept column for linear regression
    coefs, *_ = np.linalg.lstsq(X_full, y, rcond=None)
    np.testing.assert_allclose(
        coefs[1:6], PLANTED_MULTI_COEFS, atol=0.3
    )  # check that the real coefficients match the planted ones
    np.testing.assert_allclose(
        coefs[6:], 0.0, atol=0.3
    )  # check that the noise coefficients are close to zero
