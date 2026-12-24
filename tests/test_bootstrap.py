import numpy as np

from ml_model_audit.bootstrap import interval_for_seed


def test_intervals_are_ordered():
    out = interval_for_seed(0, planted_auc=0.9, n_bootstrap=50)
    for lo, hi, _ in out.values():
        assert lo < hi


def test_same_seed_gives_same_intervals():
    a = interval_for_seed(3, planted_auc=0.9, n_bootstrap=50)
    b = interval_for_seed(3, planted_auc=0.9, n_bootstrap=50)
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])


def test_seed_zero_slope_interval_contains_planted_value():
    lo, hi, planted = interval_for_seed(0, planted_auc=0.9375)["slope"]
    assert lo < planted < hi
