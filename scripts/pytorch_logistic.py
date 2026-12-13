"""
Train a one-layer PyTorch logistic model and compare it to scikit-learn's fit.

Uses generate_binary with seed 42 and 2,000 rows, split 75/25 with random_state 42, the
same split as the logistic scripts. The feature is standardized with training-set mean
and standard deviation so gradient descent converges, then the coefficients are converted
back to the original units. The model is torch.nn.Linear(1, 1) with BCEWithLogitsLoss,
trained by Adam (learning rate 0.05) for 2,000 full-batch epochs. The script prints the
PyTorch slope, intercept, and final training loss, then the scikit-learn slope and
intercept from LogisticRegression(C=np.inf) on the same rows for comparison.

Run from the repo root:
    PYTHONPATH=src python scripts/pytorch_logistic.py

Output from the run:
    torch slope: 0.9788 intercept: -4.8965 final loss: 0.3247
    sklearn slope: 0.9788 intercept: -4.8965
"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from ml_model_audit.synth import generate_binary

torch.manual_seed(42)

x, p, y = generate_binary(n_rows=2000)
X = x.reshape(-1, 1)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

mu, sd = X_train.mean(), X_train.std()
Xt = torch.tensor((X_train - mu) / sd, dtype=torch.float32)
yt = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)

layer = torch.nn.Linear(1, 1)
loss_fn = torch.nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(layer.parameters(), lr=0.05)

for epoch in range(2000):
    opt.zero_grad()
    loss = loss_fn(layer(Xt), yt)
    loss.backward()
    opt.step()

w = layer.weight.item()
b = layer.bias.item()
slope = w / sd
intercept = b - w * mu / sd

sk = LogisticRegression(C=np.inf).fit(X_train, y_train)

print(
    "torch slope:",
    round(slope, 4),
    "intercept:",
    round(intercept, 4),
    "final loss:",
    round(loss.item(), 4),
)
print(
    "sklearn slope:", round(sk.coef_[0, 0], 4), "intercept:", round(sk.intercept_[0], 4)
)
