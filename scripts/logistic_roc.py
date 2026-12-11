"""Plot the ROC curve for the fitted model and for the oracle (true probabilities).

Same data and split as logistic_eval.py: 2,000 rows, seed 42, 75/25 split. Each
point on a curve is one threshold: x is the false positive rate (share of true 0s
flagged as 1), y is the true positive rate (recall). The model curve should sit
just under the oracle curve, and both should sit above the gray diagonal, which is
random guessing. The area under each curve is its AUC. The script saves
scripts/logistic_roc.png and opens a window.

Output from the run:
    model AUC: 0.9452
    logistic_roc.png

Run from the repo root:
    PYTHONPATH=src python scripts/logistic_roc.py
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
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

fpr, tpr, _ = roc_curve(y_test, prob)
fpr_o, tpr_o, _ = roc_curve(y_test, p_test)

print("model AUC:", round(roc_auc_score(y_test, prob), 4))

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
