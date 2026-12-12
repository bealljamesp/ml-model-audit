"""Evaluate one logistic regression on a held-out test split.

Generates 2,000 rows (seed 42), splits 75/25, fits on the training rows, and
scores the test rows. Prints AUC for the model and the oracle (true probabilities
p), plus precision and recall at the default 0.5 threshold. Saves the ROC curve
for the model and the oracle to scripts/logistic_roc.png and opens a window.

The oracle AUC is the ceiling. Here the model and oracle AUCs match because both
rank rows by x in the same order. AUC cannot see the slope and intercept error;
calibration and log loss can (see logistic_calibration.py). Each point on the ROC
curve is one threshold: x is the false positive rate, y is the true positive rate
(recall). The gray diagonal is random guessing.

Run from the repo root:
    PYTHONPATH=src python scripts/logistic_eval.py

Output from the run:
    model AUC: 0.9452
    oracle AUC (true p): 0.9452
    precision: 0.8862
    recall: 0.8583

Save:
    scripts/logistic_roc.png
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score, roc_curve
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
pred = model.predict(X_test)

print("model AUC:", round(roc_auc_score(y_test, prob), 4))
print("oracle AUC (true p):", round(roc_auc_score(y_test, p_test), 4))
print("precision:", round(precision_score(y_test, pred), 4))
print("recall:", round(recall_score(y_test, pred), 4))

fpr, tpr, _ = roc_curve(y_test, prob)
fpr_o, tpr_o, _ = roc_curve(y_test, p_test)

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(fpr, tpr, label="model")
ax.plot(fpr_o, tpr_o, linestyle="--", label="oracle (true p)")
ax.plot([0, 1], [0, 1], color="gray", linewidth=0.8, label="random")
ax.set_xlabel("false positive rate")
ax.set_ylabel("true positive rate (recall)")
ax.set_title("ROC curve")
ax.legend()
fig.tight_layout()
fig.savefig("scripts/logistic_roc.png", dpi=120)
plt.show()
