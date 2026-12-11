"""Check whether the fitted probabilities match the true probabilities and the observed frequencies.

Same data and split as logistic_eval.py: 2,000 rows, seed 42, 75/25 split.
Compares log loss and Brier score for the model and the oracle, then prints
calibration bins: each bin's mean predicted probability against the observed
fraction of 1s. Each bin has about 50 test rows, so observed fractions carry
roughly ±0.07 of noise. Log loss is lower-is-better. The oracle is the best
achievable on average, not guaranteed to win on one sample.

Run from the repo root:
    PYTHONPATH=src python scripts/logistic_calibration.py

Output from the run:
    Log loss, model: 0.3013
    Log loss, oracle: 0.3011

    Brier, model: 0.0928
    Brier, oracle: 0.0928

    Predicted 0.04  Observed 0.02
    Predicted 0.15  Observed 0.23
    Predicted 0.25  Observed 0.24
    Predicted 0.35  Observed 0.24
    Predicted 0.44  Observed 0.50
    Predicted 0.55  Observed 0.50
    Predicted 0.65  Observed 0.76
    Predicted 0.76  Observed 0.77
    Predicted 0.85  Observed 0.88
    Predicted 0.96  Observed 0.96
"""

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

from ml_model_audit.synth import generate_binary

x, p, y = generate_binary(n_rows=2000)
X = x.reshape(-1, 1)

X_train, X_test, p_train, p_test, y_train, y_test = train_test_split(
    X, p, y, test_size=0.25, random_state=42
)

model = LogisticRegression(C=np.inf)
model.fit(X_train, y_train)
prob = model.predict_proba(X_test)[:, 1]

print("Log loss, model:", round(log_loss(y_test, prob), 4))
print("Log loss, oracle:", round(log_loss(y_test, p_test), 4))
print()
print("Brier, model:", round(brier_score_loss(y_test, prob), 4))
print("Brier, oracle:", round(brier_score_loss(y_test, p_test), 4))
print()

frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10)
for m, f in zip(mean_pred, frac_pos):
    print(f"Predicted {m:.2f}  Observed {f:.2f}")
