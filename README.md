# ml-model-audit

**Synthetic-data disclosure:** The synthetic parts of this project are generated, not observed. Generated values come from `src/ml_model_audit/synth.py` with a fixed seed. A few noise columns are generated inside individual scripts, also with fixed seeds. Results on synthetic data depend on those planted assumptions. 

**Purpose:** A portfolio project showing execution of the core concepts of applied ML: supervised and unsupervised learning, evaluation, explainability, time series, reproducibility, and some LLM and deep-learning work. It is a learning and demonstration project, not a production system.

**AI assistance:** The scaffold in the first commit was drafted with Claude's help. From the next commit on, I write the code myself, and Claude explains each step and reviews my work. I can explain every line that is committed here.

## Planned steps

1. Repo scaffold, README, tests run under pytest.
2. Synthetic data generator with a fixed seed, planted effects, and a ground-truth file. Tests check that reruns match and that the planted effects are present.
3. Supervised linear and logistic regression with scikit-learn.
4. Evaluation: ROC/AUC, precision/recall, calibration, cross-validation, hyperparameter tuning. Report what the models recovered and what they missed against the ground truth.
5. Unsupervised learning: k-means, hierarchical, DBSCAN, PCA, Isolation Forest.
6. Explainability with SHAP.
7. Time series ARIMA forecasting.
8. LLM / RAG module: retrieval over a small local document set, with the LLM call behind an interface so tests use a fake model.
9. PyTorch compared to scikit-learn.
10. Docker image for reproducibility.
11. Kubernetes manifests (YAML checked offline, not deployed to a cluster).
12. Regularization: ridge and lasso versions of linear regression on a synthetic dataset with 5 real features and 5 pure-noise features, all drawn from a standard normal distribution. The planted coefficients (and the zero noise coefficients) are recorded in `data/ground_truth.json`. Compare the unregularized, ridge, and lasso fits against the planted coefficients. Strength is chosen by cross-validation. Lasso should lower or zero the noise coefficients depending on the chosen alpha.  
13. Multicollinearity: two real features correlated at 0.9, with planted coefficients 2.0 and 1.0 (`generate_correlated` in `synth.py`). Measure each feature's variance inflation factor (VIF) by regressing it on the other, then compare standard errors with and without the correlation. Fix the problem by dropping one feature or combining them, and compare the standard errors again.
14. Class imbalance: a rare-event outcome with a planted base rate of about 5% (logit intercept -10.45). Compare plain logistic regression, class weights, and resampling, each evaluated at 0.5 and at a threshold set on training data to reach 80% recall. Report calibration, precision, and recall across 100 seeds.
15. Bootstrap intervals: percentile bootstrap for coefficients and AUC. Check how often the intervals cover the planted values across seeds.
16. Survival analysis: synthetic time-to-event data with a planted hazard and censoring. Kaplan-Meier curves and a Cox proportional hazards model, checked against the planted hazard ratio.

Optional:

17. Missing data: inject missingness at known rates under three mechanisms (MCAR, MAR, MNAR) in the generator. Compare complete-case analysis, mean imputation, and iterative imputation against the planted parameters. Because the mechanism is known, each method's bias can be measured.
18. EWMA: exponentially weighted moving average on a series with planted level shifts. Compare with a rolling-window mean, and test it as a drift signal.
19. GARCH(1,1) (optional, only if targeting market-risk roles): fit to a series with planted volatility clustering and check the recovered parameters.



## Status

Each item is marked built, partial, or not started. An item goes on a resume only when its code runs and its tests pass.

| # | Item | Status |
|---|------|--------|
| 1 | Repo scaffold, pytest runs | Built |
| 2 | Synthetic generator, ground-truth file, reproducibility tests | Built (recovery checked across 1,000 seeds) |
| 3 | Linear and logistic regression models (scikit-learn) | Built and tested |
| 4 | Evaluation: CV, ROC/AUC, precision/recall, calibration, tuning | Built and tested |
| 5 | Unsupervised: k-means, hierarchical, DBSCAN, PCA, Isolation Forest | Built and tested |
| 6 | SHAP explainability | Built and tested (noise feature gets a small share of attribution) |
| 7 | ARIMA time series forecasting | Built and tested (AR(1) fit; forecast only slightly better than the mean baseline) |
| 8 | LLM / RAG module (fake-model tests) | Built and tested (TF-IDF retrieval; no real LLM) |
| 9 | PyTorch model vs. scikit-learn baseline | Built and tested (coefficients match to four decimals) |
| 10 | Docker reproducibility | Built and tested (pinned requirements; tests and PyTorch script run in the container) |
| 11 | Kubernetes manifests | Built (YAML checked offline; not deployed; not checked against the Kubernetes schema) |
| 12 | Ridge and lasso regularization | Built and tested |
| 13 | Variance inflation factors and collinearity | Built and tested (VIF, standard-error comparison, drop-or-combine fix) |
| 14 | Class imbalance handling | Built and tested (plain, class-weighted, and resampled models; calibration, precision, recall across 100 seeds) |
| 15 | Bootstrap confidence intervals | Built and tested |
| 16 | Missing data under MCAR, MAR, MNAR | Built and tested |
| 17 | Survival analysis (Kaplan-Meier, Cox) | Not started |
| 18 | EWMA smoothing and drift signal | Not started |
| 19 | GARCH(1,1) (optional) | Not started |

Decision trees and gradient boosting appear only inside the SHAP work.

## Data sources

**Synthetic:** Generated by `src/ml_model_audit/synth.py`. The linear and multi generators' parameters are recorded in `data/ground_truth.json` which are created by `src/ml_model_audit/synth.py`.


## How to reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

To run the scripts from the repo root, set the source path first: `PYTHONPATH=src python scripts/<name>.py`.

With Docker:

```bash
docker build -t ml-model-audit .
docker run --rm ml-model-audit
```


## Results

### Linear regression
#### Planted slope 2.0, Intercept 5.0

- Predicted slope spread: `sd(x) = 10 / √12 ≈ 2.89, so the predicted slope spread is 1 / (√200 × 2.89) ≈ 0.0245.`
- Observed slope spread: `0.0239`

Data generated with x = rng.uniform(0, 10, size=200):
| Metric | Mean | SD
|-----|-----|-----|
Slope | 2.000689970672969 | 0.023942543264354205
Intercept | 4.995850597035213 | 0.13745348130874738

Expected (n = 150):
- Slope spread ≈ `1/(sqrt(150)*2.89) ≈ 0.028`
- Intercept spread ≈ `sqrt(1/150 + 25/1250) ≈ 0.163`
- R2 mean ≈ `0.97`

Observed (1,000 seeds; 200 generated rows split 75/25, so 150 training rows, from `scripts/multiseed_linear.py`):

- Mean slope: 2.0007, sd: 0.0279
- Mean intercept: 4.9945, sd: 0.1610
- Mean R^2: 0.9694, sd: 0.0075

### Logistic Regression
#### Planted Slope 1.0, Intercept -5.0
| Parameters | Slope Mean | SD | Intercept Mean | SD | Comments |
|-----|-----|-----|-----|-----|-----|
200 rows, 1,000 seeds | 1.028 | 0.146 | -5.14 | 0.781 | Small upward bias in the slope
2,000 rows, 1,000 seeds | 1.005 | 0.043 | -5.02 | 0.225 | Bias shrinks as n grows

Logistic regression evaluation (2,000 rows, seed 42, 75/25 split unless noted):
- AUC: model 0.9452, oracle 0.9452 (identical ranking; AUC cannot see the parameter error).
- Precision 0.8862 and recall 0.8583 at threshold 0.5. Precision rises and recall falls as the threshold goes up.
- Log loss: model 0.3013, oracle 0.3011. Calibration bins are close to predicted = observed.
- 5-fold cross-validation: AUC mean 0.9379 (sd 0.0049); log loss mean 0.3192 (sd 0.0124).
- Tuning C over 0.01 to infinity: C = 0.01 is worse (log loss 0.3305); C of 0.1 or more is identical (0.3253). Held-out test log loss 0.3013.

### Unsupervised learning (synthetic clusters, planted centers (0,0), (5,5), (0,6), 200 rows, seed 42):
- k-means, k = 3: adjusted Rand index 1.0; fitted centers within 0.19 of the planted centers.
- Choosing k: silhouette peaks at k = 3 (0.679); inertia drops sharply up to k = 3 and flattens after.
- DBSCAN (eps 1.0, min_samples 5): 3 clusters, 10 noise points, adjusted Rand index 1.0 on non-noise points. The noise points are the tails, 2.2 to 3.5 from the nearest center.
- Isolation Forest (contamination 0.05): flags 10 points, 7 shared with DBSCAN noise; the five most anomalous points are all DBSCAN noise.
- Hierarchical, k = 3: ward 0.9694, average 0.9856, complete 0.9856, single 0.5012 (single chains through bridge points).
- PCA on two signal columns plus three noise columns: the first two components explain 0.998 of the variance.

### SHAP (gradient boosting on x plus a noise feature, 2,000 rows):
- Mean |SHAP|: x 2.62, noise 0.20. The noise share falls as trees get shallower: 0.039 at depth 1, 0.071 at depth 3.

### ARIMA (AR(1), planted phi 0.7, 300 steps, 250 train):
- Fitted phi 0.6903. RMSE over a 50-step forecast of the 50 held-out values: ARIMA 1.0547 against 1.0863 for the training-mean baseline.

### PyTorch (one-layer logistic model, standardized x):
- Slope 0.9788 and intercept -4.8965 from both PyTorch and scikit-learn.

### Docker: image built from pinned requirements (numpy 2.5.5, scikit-learn 1.9.1, torch 2.6.0, and others). 
- All 17 tests pass in the container. OPENBLAS_CORETYPE=ARMV8 is set because numpy's default BLAS crashed on this ARM host.

### Multifeature regression (OLS, ridge, lasso)

Setup: 200 rows, seed 42, 75/25 split with random_state 42. All features are standard normal. The planted coefficients for features 1 to 5 are 2.0, -1.0, 0.5, 3.0, and -2.0. Features 6 to 10 are pure noise, with planted coefficient 0.

- OLS and ridge (alpha 0.1) give nearly identical coefficients, and neither sets any coefficient to exactly zero.
- Lasso at the cross-validated alpha (0.0047) zeroes one of five noise coefficients and keeps all five real ones.
- Larger penalties zero more noise, but they also zero real coefficients. At alpha 0.3, lasso zeroes all five noise coefficients and the planted 0.5 coefficient. At alpha 1.0, it zeroes all five noise coefficients and the planted -1.0 and 0.5 coefficients.

```
Zero counts (real / noise):
OLS:                           0 / 0
Ridge (alpha 0.1):             0 / 0
Lasso (alpha 0.1):             0 / 4
Lasso (alpha 0.3):             1 / 5
Lasso (alpha 1.0):             2 / 5
LassoCV (alpha 0.0047):        0 / 1
Lasso log space (alpha 0.0043): 0 / 1
```

### 13. Multicollinearity (two correlated features, ρ = 0.9, n = 200, seed 42)

- Regressing x₁ on x₂ gives R² = 0.835, so VIF = 1 / (1 − 0.835) = 6.06. The theoretical value is R² = ρ² = 0.81, VIF = 5.26; the gap is sampling noise.
- Standard errors with the correlation are about 2.3 to 2.5 times the uncorrelated case, matching √VIF.

| Model | b₁ (planted 2.0) | SE | b₂ (planted 1.0) | SE |
|---|---|---|---|---|
| ρ = 0.9 | 2.128 | 0.179 | 0.890 | 0.183 |
| ρ = 0.0 | 1.982 | 0.073 | 0.947 | 0.079 |

- With the correlation, both estimates stay within one standard error of the planted values. The loss is in precision, not bias.
- The two datasets share the same random draws, so the intercept (4.931) is identical in both.

Fix comparison (same data):

| Model | Estimate | SE | Planted | Comment |
|---|---|---|---|---|
| Both features, x₁ | 2.128 | 0.179 | 2.0 | unbiased, wide SE |
| Drop x₂, x₁ | 2.922 | 0.077 | 2.0 | smaller SE, biased upward (≈ 2.9 expected) |
| Combined z = (x₁ + x₂)/2 | 3.034 | 0.077 | 3.0 (sum) | unbiased for the joint effect, cannot split it |


### Class imbalance (rare events)

Setup: 2,000 rows per seed for seeds 0 to 99, planted logit intercept -10.45. The population base rate is 4.9%, and the sample rate averages about 5%. The data use a 75/25 split with random_state 42. Each method is evaluated at 0.5, and at a threshold set on training scores to reach 80% recall. Values are mean (population SD) across seeds. Source: `scripts/class_imbalance_compare.py`.

| Method | Calibration ratio | Precision at 0.5 | Recall at 0.5 | Precision at 80% recall | Recall at 80% recall |
|---|---|---|---|---|---|
| Plain logistic | 1.00 (0.09) | 0.000 (0.000) | 0.000 (0.000) | 0.215 (0.047) | 0.789 (0.104) |
| Class weights | 5.26 (0.46) | 0.177 (0.035) | 0.888 (0.072) | 0.215 (0.047) | 0.789 (0.104) |
| Resampling | 5.24 (0.47) | 0.178 (0.036) | 0.889 (0.072) | 0.215 (0.047) | 0.789 (0.104) |

- The plain model is calibrated on average, but it flags no rows at 0.5. Its precision there is undefined, and the script reports it as 0.
- Class weights and resampling inflate the predicted probabilities about five times. Their default threshold works only because of that inflation.
- At a matched recall, all three methods give the same precision and recall. With one feature, the methods rank rows the same way, so they differ only in calibration and where the threshold falls.
- The 80% target is met on average, but the spread across seeds is wide. Recall varies by about 0.10, because each test set has only about 23 positives.


### Bootstrap Confidence Intervals 
-   `scripts/bootstrap_intervals.py` fits a logistic regression on synthetic data with planted slope 1.0 and intercept -5.0. For each of 1,000 seeds, it bootstraps the sample 500 times and builds 95% percentile intervals for the slope, intercept, and AUC. Coverage is the share of seeds whose interval contains the planted value. The AUC target is the population AUC, 0.937, computed from 1,000,000 rows.
-   Possible refactor: pass the data in as arguments, so the bootstrap code works on any dataset and the script decides where the data comes from.

| Rows per seed | Target | Coverage | Mean width |
|---|---|---|---|
| 200 | slope | 0.923 | 0.597 |
| 200 | intercept | 0.920 | 3.129 |
| 200 | AUC | 0.938 | 0.063 |
| 500 | slope | 0.939 | 0.348 |
| 500 | intercept | 0.947 | 1.827 |
| 500 | AUC | 0.952 | 0.040 |

-   At 200 rows, the slope and intercept intervals under-cover, with coverage about 4 standard errors below 0.95. At 500 rows, all three targets are within about 1.6 standard errors of 0.95, so the intervals are close to correctly calibrated. The slope is the one result that could still be slightly low. With 1,000 seeds, the standard error of a coverage rate is about 0.007. An earlier 200-seed run gave lower coverage (0.89 for the slope), which shows how noisy coverage estimates from few seeds can be. An earlier version of the AUC check used the sample's own AUC as its target and returned 100% coverage, so it couldn't fail. The population AUC replaced it.


### Missing Data

-   `scripts/missing_data.py` generates correlated features (ρ = 0.9, planted slopes 2.0 on `x1` and 1.0 on `x2`), sets 30% of `y` to missing under each mechanism, and fits complete-case regressions with and without `x2`. Bias is the mean slope across 1,000 seeds minus 2.0.

| Mechanism | x1 only bias | x1 + x2 bias |
|---|---|---|
| MCAR | 0.900 | 0.001 |
| MAR | 0.755 | -0.000 |
| MNAR | 0.575 | -0.197 |

-   Under MCAR, complete-case regression is unbiased once the omitted variable is included. The `x1`-only bias of 0.9 is the omitted-variable effect, 0.9 × 1.0, not a missing-data effect.
-   Under MAR, including `x2` removes the bias, as expected. The `x1`-only value is smaller than under MCAR because selecting on `x2` shrinks its spread in the sample.
-   Under MNAR, both models are biased. Dropping rows where `y` is high pulls the slope down even with `x2` in the model.