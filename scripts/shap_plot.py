"""Plot a SHAP summary (beeswarm) for the gradient-boosted classifier on the test rows.

Same data and model as shap_fit.py: generate_binary with seed 42 and 2,000 rows, plus a
noise feature from a separate generator (seed 42), split 75/25 with random_state 42, and
GradientBoostingClassifier with random_state 42 at its default depth of 3. Each dot is
one test row. Its horizontal position is that row's SHAP value for the feature, and its
color is the feature's value (red high, blue low). For x, red dots should sit to the
right, since higher x raises the predicted probability. The noise feature's dots should
cluster near zero with no color pattern. The script saves scripts/shap_summary.png and
opens a window. It prints nothing.

Run from the repo root:
    PYTHONPATH=src python scripts/shap_plot.py

Observed:
    Observed: x spans about -4 to 4 in SHAP units with red on the right. The noise
    feature spans about -1 to 1.

Saved:
    scripts/shap_summary.png
"""

import matplotlib.pyplot as plt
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

shap.summary_plot(values, X_test, feature_names=["x", "noise"], show=False)
plt.savefig("scripts/shap_summary.png", dpi=120, bbox_inches="tight")
plt.show()
