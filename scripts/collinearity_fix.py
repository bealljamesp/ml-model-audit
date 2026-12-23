"""Compare standard errors for two correlated features under three models.

Uses generate_correlated with rho 0.9, seed 42, and 200 rows. No train/test split.
Fits OLS on both features, on x1 alone, and on the average of both features,
and prints the estimates and standard errors for each model.

Run from the repo root:
    PYTHONPATH=src python scripts/collinearity_fix.py

Output from the run:
    both features params: [4.931 2.128 0.89 ] SEs: [0.072 0.179 0.183]
    drop x2 params: [4.916 2.922] SEs: [0.076 0.077]
    combined z params: [4.94  3.034] SEs: [0.074 0.077]
"""

import statsmodels.api as sm

from ml_model_audit.synth import generate_correlated

X, y = generate_correlated()
z = X.mean(axis=1)

models = {
    "both features": (X, y),
    "drop x2": (X[:, [0]], y),
    "combined z": (z, y),
}

for name, (features, outcome) in models.items():
    res = sm.OLS(outcome, sm.add_constant(features)).fit()
    print(name, "params:", res.params.round(3), "SEs:", res.bse.round(3))
