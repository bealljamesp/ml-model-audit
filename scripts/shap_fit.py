"""
Explain a gradient-boosted classifier with SHAP and check the attributions.

Uses generate_binary with seed 42 and 2,000 rows, then adds one noise feature from a
separate generator (seed 42). Only x drives the planted probability, so SHAP should
attribute much more to x than to the noise feature. Data is split 75/25 (random_state
42). The model is GradientBoostingClassifier with random_state 42. The script prints
the mean absolute SHAP value per feature and the largest gap between the sum of SHAP
values plus the base value and the model's own decision function. That gap should be
near zero, since SHAP values add up exactly to the model's output.

Run from the repo root:
    PYTHONPATH=src python scripts/shap_fit.py

Output from the run:
    mean |SHAP| x: 2.6164 noise: 0.1994
    max additivity gap: 0.0
"""

import numpy as np
import shap
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from ml_model_audit.synth import generate_binary

x, p, y = generate_binary(n_rows=2000)
rng = np.random.default_rng(42)
noise_feature = rng.normal(0.0, 1.0, size=2000)
X = np.column_stack([x, noise_feature])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = GradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)

explainer = shap.TreeExplainer(model)
values = explainer(X_test).values

mean_abs = np.abs(values).mean(axis=0)
print("mean |SHAP| x:", round(mean_abs[0], 4), "noise:", round(mean_abs[1], 4))

check = explainer.expected_value + values.sum(axis=1)
print(
    "max additivity gap:",
    round(np.max(np.abs(check - model.decision_function(X_test))), 6),
)
