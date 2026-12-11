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
