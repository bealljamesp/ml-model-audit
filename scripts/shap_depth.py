"""
Compare SHAP attributions for gradient-boosted trees of depth 1, 2, and 3.

Same data as shap_fit.py: generate_binary with seed 42 and 2,000 rows, plus one noise
feature from a separate generator (seed 42), split 75/25 with random_state 42. Only x
drives the planted probability. For each max_depth, the script fits
GradientBoostingClassifier with random_state 42 and prints the mean absolute SHAP value
for x and for the noise feature, plus the noise feature's share of the total. Shallower
trees can fit fewer chance patterns, so the noise share should fall as depth drops.

Run from the repo root:
    PYTHONPATH=src python scripts/shap_depth.py

Output from the run:
    max_depth 1  mean |SHAP| x 2.3561  noise 0.0960  noise share 0.0391
    max_depth 2  mean |SHAP| x 2.5387  noise 0.1243  noise share 0.0467
    max_depth 3  mean |SHAP| x 2.6164  noise 0.1994  noise share 0.0708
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

for depth in [1, 2, 3]:
    model = GradientBoostingClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    explainer = shap.TreeExplainer(model)
    values = explainer(X_test).values
    mean_abs = np.abs(values).mean(axis=0)
    share = mean_abs[1] / mean_abs.sum()
    print(
        f"max_depth {depth}  mean |SHAP| x {mean_abs[0]:.4f}  noise {mean_abs[1]:.4f}  noise share {share:.4f}"
    )
