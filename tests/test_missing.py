import numpy as np

from ml_model_audit.missing import complete_case_slopes


def test_full_model_unbiased_under_mcar():
    full = [complete_case_slopes(seed, "mcar")[1] for seed in range(100)]
    assert abs(np.mean(full) - 2.0) < 0.1


def test_full_model_unbiased_under_mar():
    full = [complete_case_slopes(seed, "mar")[1] for seed in range(100)]
    assert abs(np.mean(full) - 2.0) < 0.1


def test_full_model_biased_under_mnar():
    full = [complete_case_slopes(seed, "mnar")[1] for seed in range(100)]
    assert np.mean(full) - 2.0 < -0.1
