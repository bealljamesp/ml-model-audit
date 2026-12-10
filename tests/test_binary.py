import numpy as np

from ml_model_audit.synth import (
    PLANTED_LOGIT_INTERCEPT,
    PLANTED_LOGIT_SLOPE,
    generate_binary,
    sigmoid,
)


def test_same_seed_gives_same_binary_data():
    x1, p1, y1 = generate_binary(seed=7)
    x2, p2, y2 = generate_binary(seed=7)
    assert np.array_equal(x1, x2)
    assert np.array_equal(p1, p2)
    assert np.array_equal(y1, y2)


def test_labels_are_zero_or_one():
    _, _, y = generate_binary()
    assert set(np.unique(y)) <= {0, 1}


def test_probabilities_follow_planted_logit():
    x, p, _ = generate_binary()
    expected = sigmoid(PLANTED_LOGIT_SLOPE * x + PLANTED_LOGIT_INTERCEPT)
    assert np.allclose(p, expected)


def test_class_balance_near_half():
    _, _, y = generate_binary()
    assert abs(y.mean() - 0.5) < 0.1
