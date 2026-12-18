"""Compare unregularized, ridge, and lasso regression on the multi-feature dataset.

Uses generate_multi with seed 42 and 200 rows, split 75/25 with random_state=42.
Reports each model's coefficients against the planted values, and the number of
noise coefficients each model sets to zero.

Run from the repo root:
    PYTHONPATH=src python scripts/regularization_compare.py

Output from the run:
    OLS coefficients: [ 2.17944362e+00 -9.94564768e-01  4.78888224e-01  3.06438083e+00
    -2.00025618e+00  9.17830329e-02 -8.24186368e-03  1.38443265e-01
    -1.20685375e-03  1.21270781e-01]
    Ridge coefficients: [ 2.17767917e+00 -9.93788712e-01  4.78178620e-01  3.06208663e+00
    -1.99845741e+00  9.18547729e-02 -8.59785619e-03  1.38096248e-01
    -1.22046333e-03  1.21029033e-01]
    Lasso (0.1) coefficients: [ 2.01618433 -0.89980397  0.28438503  2.95604728 -1.87470662  0.
    -0.          0.         -0.          0.0076634 ]
    Lasso (0.3) coefficients: [ 1.7478897  -0.66504252  0.          2.74233376 -1.62040173  0.
    -0.          0.         -0.          0.        ]
    Lasso (1.0) coefficients: [ 0.92908309 -0.          0.          1.94539915 -0.76277853  0.
    -0.          0.         -0.          0.        ]
    LassoCV coefficients: [ 2.17190708 -0.99028592  0.46982807  3.05966751 -1.99459829  0.08602657
    -0.00465065  0.13148633 -0.          0.11569989]
    Lasso (log space) coefficients: [ 2.17258855 -0.99067493  0.47064905  3.06008037 -1.99511749  0.08653917
    -0.00498213  0.13212623 -0.          0.1161984 ]

    Planted coefficients: [2.0, -1.0, 0.5, 3.0, -2.0]

    Number of noise coefficients set to zero:

    OLS: 0
    Ridge (Alpha = 0.1 ): 0
    Lasso (0.1) real zeros: 0
    Lasso (0.1) noise zeros: 4
    Lasso (0.3) real zeros: 1
    Lasso (0.3) noise zeros: 5
    Lasso (1.0) real zeros: 2
    Lasso (1.0) noise zeros: 5
    LassoCV (Alpha = 0.004704736748587397 ) real zeros: 0
    LassoCV (Alpha = 0.004704736748587397 ) noise zeros: 1
    Lasso_log_space (Alpha = 0.004281332398719396 ) real zeros: 0
    Lasso_log_space (Alpha = 0.004281332398719396 ) noise zeros: 1
"""

import numpy as np
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import train_test_split

from ml_model_audit.synth import PLANTED_MULTI_COEFS, generate_multi

X, y = generate_multi()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

ols = LinearRegression().fit(X_train, y_train)
ridge = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X_train, y_train)
lasso_CV = LassoCV(cv=5).fit(X_train, y_train)
lasso_log_space = LassoCV(alphas=np.logspace(-3, 1, 20), cv=5).fit(X_train, y_train)
lasso_01 = Lasso(alpha=0.1).fit(X_train, y_train)
lasso_03 = Lasso(alpha=0.3).fit(X_train, y_train)
lasso_10 = Lasso(alpha=1.0).fit(X_train, y_train)


print("OLS coefficients:", ols.coef_)
print("Ridge coefficients:", ridge.coef_)
print("Lasso (0.1) coefficients:", lasso_01.coef_)
print("Lasso (0.3) coefficients:", lasso_03.coef_)
print("Lasso (1.0) coefficients:", lasso_10.coef_)
print("LassoCV coefficients:", lasso_CV.coef_)
print("Lasso (log space) coefficients:", lasso_log_space.coef_)
print("\nPlanted coefficients:", PLANTED_MULTI_COEFS)

print("\nNumber of noise coefficients set to zero:\n")
print("OLS:", np.sum(ols.coef_[len(PLANTED_MULTI_COEFS) :] == 0))
print(
    "Ridge (Alpha =",
    ridge.alpha_,
    "):",
    np.sum(ridge.coef_[len(PLANTED_MULTI_COEFS) :] == 0),
)
print("Lasso (0.1) real zeros:", np.sum(lasso_01.coef_[:5] == 0))
print("Lasso (0.1) noise zeros:", np.sum(lasso_01.coef_[5:] == 0))
print("Lasso (0.3) real zeros:", np.sum(lasso_03.coef_[:5] == 0))
print("Lasso (0.3) noise zeros:", np.sum(lasso_03.coef_[5:] == 0))
print("Lasso (1.0) real zeros:", np.sum(lasso_10.coef_[:5] == 0))
print("Lasso (1.0) noise zeros:", np.sum(lasso_10.coef_[5:] == 0))
print(
    "LassoCV (Alpha =",
    lasso_CV.alpha_,
    ") real zeros:",
    np.sum(lasso_CV.coef_[:5] == 0),
)
print(
    "LassoCV (Alpha =",
    lasso_CV.alpha_,
    ") noise zeros:",
    np.sum(lasso_CV.coef_[5:] == 0),
)
print(
    "Lasso_log_space (Alpha =",
    lasso_log_space.alpha_,
    ") real zeros:",
    np.sum(lasso_log_space.coef_[:5] == 0),
)
print(
    "Lasso_log_space (Alpha =",
    lasso_log_space.alpha_,
    ") noise zeros:",
    np.sum(lasso_log_space.coef_[5:] == 0),
)
