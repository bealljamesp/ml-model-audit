"""Tune the regularization strength C with 5-fold cross-validation on the training rows.

Generates 2,000 rows (seed 42) and splits 75/25. GridSearchCV tries each value of C
in the grid with 5-fold cross-validation on the training rows and picks the one with
the lowest log loss. The held-out test rows are scored once, with the chosen C.
With one feature and 2,000 rows, the penalty should matter little, so the differences
between C values should be small.

Run from the repo root:
    PYTHONPATH=src python scripts/logistic_tune.py

Output from the run:
    best C: 1.0
    C 0.01  mean CV log loss 0.3305
    C 0.1  mean CV log loss 0.3253
    C 1.0  mean CV log loss 0.3253
    C 10.0  mean CV log loss 0.3253
    C 100.0  mean CV log loss 0.3253
    C inf  mean CV log loss 0.3253
    test log loss: 0.3013
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, train_test_split

from ml_model_audit.synth import generate_binary

x, p, y = generate_binary(n_rows=2000)
X = x.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

grid = {"C": [0.01, 0.1, 1.0, 10.0, 100.0, np.inf]}
search = GridSearchCV(LogisticRegression(), grid, cv=5, scoring="neg_log_loss")
search.fit(X_train, y_train)

print("best C:", search.best_params_["C"])
for c, score in zip(
    search.cv_results_["param_C"], search.cv_results_["mean_test_score"]
):
    print(f"C {c}  mean CV log loss {-score:.4f}")

best = search.best_estimator_
test_prob = best.predict_proba(X_test)[:, 1]
print("test log loss:", round(log_loss(y_test, test_prob), 4))
