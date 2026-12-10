import numpy as np
from sklearn.linear_model import LogisticRegression

from ml_model_audit.synth import (
    PLANTED_LOGIT_INTERCEPT,
    PLANTED_LOGIT_SLOPE,
    generate_binary,
)

N_SEEDS = 1000

slopes = []
intercepts = []

for seed in range(N_SEEDS):
    x, p, y = generate_binary(seed=seed, n_rows=2000)
    X = x.reshape(-1, 1)
    model = LogisticRegression(C=np.inf)
    model.fit(X, y)
    slopes.append(model.coef_[0, 0])
    intercepts.append(model.intercept_[0])

slopes = np.array(slopes)
intercepts = np.array(intercepts)

print(
    "slope:     mean",
    round(slopes.mean(), 4),
    "sd",
    round(slopes.std(ddof=1), 4),
    "planted",
    PLANTED_LOGIT_SLOPE,
)
print(
    "intercept: mean",
    round(intercepts.mean(), 4),
    "sd",
    round(intercepts.std(ddof=1), 4),
    "planted",
    PLANTED_LOGIT_INTERCEPT,
)

# print(model.coef_.shape, model.intercept_.shape)
