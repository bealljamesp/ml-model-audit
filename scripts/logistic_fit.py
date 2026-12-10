import numpy as np
from sklearn.linear_model import LogisticRegression

from ml_model_audit.synth import (
    PLANTED_LOGIT_INTERCEPT,
    PLANTED_LOGIT_SLOPE,
    generate_binary,
)

x, p, y = generate_binary()
X = x.reshape(-1, 1)

model = LogisticRegression(C=np.inf)
model.fit(X, y)

print("planted slope:", PLANTED_LOGIT_SLOPE, "fitted:", round(model.coef_[0, 0], 3))
print(
    "planted intercept:",
    PLANTED_LOGIT_INTERCEPT,
    "fitted:",
    round(model.intercept_[0], 3),
)
