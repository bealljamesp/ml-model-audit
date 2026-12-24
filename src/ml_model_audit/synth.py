"""
Synthetic data generation for ml-model-audit.
Fixed random seed for reproducibility.
Effects will be recorded in data/ground_truth.json
"""

import json
from pathlib import Path

import numpy as np

# fixed random seed
SEED = 42

# sample size
N_ROWS = 200

# range of x values for synthetic data
X_LOW = 0
X_HIGH = 10

# planted effect: y = PLANTED_SLOPE * x + PLANTED_INTERCEPT + noise
PLANTED_SLOPE = 2.0
PLANTED_INTERCEPT = 5.0

# planted effect: logit(p) = PLANTED_LOGIT_SLOPE * x + PLANTED_LOGIT_INTERCEPT
PLANTED_LOGIT_INTERCEPT = -5.0
PLANTED_LOGIT_SLOPE = 1.0

# noise: random scatter for y. NOISE_STD controls the standard deviation of the noise
NOISE_STD = 1.0


# ---- Linear data: y = slope * x + intercept + noise, x uniform on [X_LOW, X_HIGH] ----
# x is drawn first, then the noise. Keep this order so reruns with the same seed match.
def generate(
    seed=SEED,
    n_rows=N_ROWS,
    x_low=X_LOW,
    x_high=X_HIGH,
    slope=PLANTED_SLOPE,
    intercept=PLANTED_INTERCEPT,
    noise_std=NOISE_STD,
):
    """return x and y arrays with planted linear effect and added noise"""
    rng = np.random.default_rng(seed)
    x = rng.uniform(x_low, x_high, size=n_rows)
    noise = rng.normal(loc=0.0, scale=noise_std, size=n_rows)
    y = slope * x + intercept + noise
    return x, y


# Logistic data: p = sigmoid(logit_slope * x + logit_intercept), y is Bernoulli(p)
# Maps any real number to (0, 1); used to turn the planted logit into a probability.
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# Draws x, then one Bernoulli draw per row. The labels are random, so the planted p is the truth.
def generate_binary(
    seed=SEED,
    n_rows=N_ROWS,
    x_low=X_LOW,
    x_high=X_HIGH,
    logit_slope=PLANTED_LOGIT_SLOPE,
    logit_intercept=PLANTED_LOGIT_INTERCEPT,
):
    """return x and y arrays with planted logistic effect"""
    rng = np.random.default_rng(seed)
    x = rng.uniform(x_low, x_high, size=n_rows)
    logit_p = logit_slope * x + logit_intercept
    p = sigmoid(logit_p)
    y = rng.binomial(1, p)
    return x, p, y


# Cluster data: rows come from three planted centers with Gaussian scatter
# true_label is drawn first, then the scatter around each row's center.
PLANTED_CENTERS = [(0.0, 0.0), (5.0, 5.0), (0.0, 6.0)]
CLUSTER_STD = 1.0


def generate_clusters(
    seed=SEED, n_rows=N_ROWS, centers=PLANTED_CENTERS, std=CLUSTER_STD
):
    rng = np.random.default_rng(seed)
    centers = np.asarray(centers)
    k = len(centers)
    true_label = rng.integers(0, k, size=n_rows)
    X = centers[true_label] + rng.normal(0.0, std, size=(n_rows, 2))
    return X, true_label


PLANTED_AR_PHI = 0.7
SERIES_NOISE_STD = 1.0


# AR(1) series: y[t] = phi * y[t-1] + eps[t], starting from y[0] = eps[0]
# All eps values are drawn up front, then the recursion builds the series.
def generate_ar1(
    seed=SEED, n_steps=300, phi=PLANTED_AR_PHI, noise_std=SERIES_NOISE_STD
):
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, noise_std, size=n_steps)
    y = np.zeros(n_steps)
    y[0] = eps[0]
    for t in range(1, n_steps):
        y[t] = phi * y[t - 1] + eps[t]
    return y


# Generate multifeature synthetic data with multiple planted coefficients and noise features
PLANTED_MULTI_COEFS = [2.0, -1.0, 0.5, 3.0, -2.0]
N_NOISE_FEATURES = 5
MULTI_INTERCEPT = 5.0
MULTI_NOISE_STD = 1.0


def generate_multi(
    seed=SEED,
    n_rows=N_ROWS,
    planted_coefs=PLANTED_MULTI_COEFS,
    n_noise_features=N_NOISE_FEATURES,
    intercept=MULTI_INTERCEPT,
    noise_std=MULTI_NOISE_STD,
):
    """return X with standard normal real and noise features, and y with planted linear effects"""
    rng = np.random.default_rng(seed)
    n_features = len(planted_coefs) + n_noise_features
    X = rng.normal(0.0, 1.0, size=(n_rows, n_features))
    y = X[:, : len(planted_coefs)] @ np.asarray(planted_coefs) + intercept
    y += rng.normal(0.0, noise_std, size=n_rows)
    return X, y


# Correlated-feature data: two real features with correlation CORR_RHO
CORR_RHO = 0.9
CORR_COEFS = [2.0, 1.0]
CORR_INTERCEPT = 5.0
CORR_NOISE_STD = 1.0


def generate_correlated(
    seed=SEED,
    n_rows=N_ROWS,
    rho=CORR_RHO,
    planted_coefs=CORR_COEFS,
    intercept=CORR_INTERCEPT,
    noise_std=CORR_NOISE_STD,
):
    """return X with standard normal features correlated at rho, and y with planted linear effects"""
    rng = np.random.default_rng(seed)
    n_features = len(planted_coefs)
    cov = np.eye(n_features)
    for i in range(n_features):
        for j in range(n_features):
            if i != j:
                cov[i, j] = rho
    X = rng.multivariate_normal(np.zeros(n_features), cov, size=n_rows)
    y = X @ np.asarray(planted_coefs) + intercept
    y += rng.normal(0.0, noise_std, size=n_rows)
    return X, y


def apply_missing(X, y, mechanism, seed=SEED, rate=0.3):
    rng = np.random.default_rng(seed)
    if mechanism == "mcar":
        missing = rng.random(len(y)) < rate
    elif mechanism == "mar":
        missing = X[:, 1] > np.quantile(X[:, 1], 1 - rate)
    elif mechanism == "mnar":
        missing = y > np.quantile(y, 1 - rate)
    else:
        raise ValueError(f"unknown mechanism: {mechanism}")
    y_obs = y.astype(float).copy()
    y_obs[missing] = np.nan
    return y_obs


def ground_truth_linear(
    seed=SEED,
    n_rows=N_ROWS,
    x_low=X_LOW,
    x_high=X_HIGH,
    planted_slope=PLANTED_SLOPE,
    planted_intercept=PLANTED_INTERCEPT,
    noise_std=NOISE_STD,
):
    """return the ground truth dictionary for the planted effect"""
    return {
        "seed": seed,
        "n_rows": n_rows,
        "x_low": x_low,
        "x_high": x_high,
        "planted_slope": planted_slope,
        "planted_intercept": planted_intercept,
        "noise_std": noise_std,
        "numpy_version": np.__version__,
    }


def ground_truth_multi(
    seed=SEED,
    n_rows=N_ROWS,
    planted_coefs=PLANTED_MULTI_COEFS,
    n_noise_features=N_NOISE_FEATURES,
    intercept=MULTI_INTERCEPT,
    noise_std=MULTI_NOISE_STD,
):
    """return the ground truth dictionary for the multi-feature generator"""
    return {
        "seed": seed,
        "n_rows": n_rows,
        "feature_distribution": "standard normal",
        "planted_coefs": list(planted_coefs),
        "n_noise_features": n_noise_features,
        "planted_intercept": intercept,
        "noise_std": noise_std,
        "numpy_version": np.__version__,
    }


def ground_truth_correlated(
    seed=SEED,
    n_rows=N_ROWS,
    rho=CORR_RHO,
    planted_coefs=CORR_COEFS,
    intercept=CORR_INTERCEPT,
    noise_std=CORR_NOISE_STD,
):
    """return the ground truth dictionary for the correlated-feature generator"""
    return {
        "seed": seed,
        "n_rows": n_rows,
        "feature_distribution": "correlated normal",
        "rho": rho,
        "planted_coefs": list(planted_coefs),
        "planted_intercept": intercept,
        "noise_std": noise_std,
        "numpy_version": np.__version__,
    }


CLASS_IMBALANCE_LOGIT_INTERCEPT = -10.45
CLASS_IMBALANCE_N_ROWS = 2000


def ground_truth_class_imbalance(
    seed=SEED,
    n_rows=CLASS_IMBALANCE_N_ROWS,
    logit_intercept=CLASS_IMBALANCE_LOGIT_INTERCEPT,
):
    """return the ground truth dictionary for the class-imbalance generator"""
    return {
        "seed": seed,
        "n_rows": n_rows,
        "logit_intercept": logit_intercept,
        "numpy_version": np.__version__,
    }


def write_ground_truth(file_path="data/ground_truth.json"):
    """save the ground truth dictionaries for each generator to one JSON file"""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    truth = {
        "linear": ground_truth_linear(),
        "multi": ground_truth_multi(),
        "correlated": ground_truth_correlated(),
        "class_imbalance": ground_truth_class_imbalance(),
    }
    file_path.write_text(json.dumps(truth, indent=4))
    return file_path
