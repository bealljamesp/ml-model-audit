"""Sweep the classification threshold and report precision and recall at each value.

Same data and split as logistic_eval.py: 2,000 rows, seed 42, 75/25 split. Fits
one logistic regression, then labels a test row 1 when its predicted probability
is at least the threshold t. Precision rises and recall falls as t goes up.
At t = 0.5 the numbers match logistic_eval.py. The threshold is a cost choice,
not a model property: lower t catches more true 1s at the price of more false
alarms, and higher t does the reverse.

Run from the repo root:
    PYTHONPATH=src python scripts/logistic_threshold.py

Output from the run:
    threshold 0.1  precision 0.7031  recall 0.9882
    threshold 0.2  precision 0.7610  recall 0.9528
    threshold 0.3  precision 0.8131  recall 0.9252
    threshold 0.4  precision 0.8493  recall 0.9094
    threshold 0.5  precision 0.8862  recall 0.8583
    threshold 0.6  precision 0.9060  recall 0.8346
    threshold 0.7  precision 0.9202  recall 0.7717
    threshold 0.8  precision 0.9454  recall 0.6811
    threshold 0.9  precision 0.9597  recall 0.5630
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split

from ml_model_audit.synth import generate_binary

x, p, y = generate_binary(n_rows=2000)
X = x.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = LogisticRegression(C=np.inf)
model.fit(X_train, y_train)
prob = model.predict_proba(X_test)[:, 1]

for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    pred = (prob >= t).astype(int)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    print(f"threshold {t:.1f}  precision {prec:.4f}  recall {rec:.4f}")
