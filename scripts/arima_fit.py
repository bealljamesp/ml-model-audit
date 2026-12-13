"""
Fit an AR(1) model with ARIMA(1, 0, 0) to a synthetic series and forecast ahead.

Uses generate_ar1 with the default seed (42) and 300 steps, with planted phi 0.7. The
first 250 values are the training set and the last 50 are held out. The script prints
the fitted AR coefficient against the planted 0.7, then the root mean squared error of
a 50-step forecast against the held-out values and of a baseline that predicts the
training mean. Forecast accuracy decays toward the mean as the horizon grows, so the
model should beat the baseline only for the first few steps; over all 50, the gap is
expected to be small.

Run from the repo root:
    PYTHONPATH=src python scripts/arima_fit.py

Output from the run:
    planted phi: 0.7 fitted phi: 0.6903
    RMSE, ARIMA(1,0,0) forecast: 1.0547
    RMSE, training-mean baseline: 1.0863
"""

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from ml_model_audit.synth import PLANTED_AR_PHI, generate_ar1

y = generate_ar1(n_steps=300)
train, test = y[:250], y[250:]

res = ARIMA(train, order=(1, 0, 0)).fit()
print("planted phi:", PLANTED_AR_PHI, "fitted phi:", round(res.arparams[0], 4))

forecast = res.forecast(steps=50)
baseline = np.full(50, train.mean())
rmse = lambda pred: round(np.sqrt(np.mean((pred - test[:50]) ** 2)), 4)
print("RMSE, ARIMA(1,0,0) forecast:", rmse(forecast))
print("RMSE, training-mean baseline:", rmse(baseline))
