"""
Bootstrap 95% intervals for the slope, intercept, and AUC of a logistic regression, checked for coverage across 1,000 seeds.

Each seed generates 200 or 500 rows with generate_binary (planted slope 1.0, intercept -5.0). Each seed's sample is bootstrapped 500 times with its own resampling seed (seed + 1000). The AUC target is the population AUC, computed from 1,000,000 rows (seed 999). Coverage is the share of seeds whose interval contains the planted value.

Run: PYTHONPATH=src python scripts/bootstrap_intervals.py

Output:
    200 slope coverage: 0.923 mean width: 0.597
    200 intercept coverage: 0.92 mean width: 3.129
    200 AUC coverage: 0.938 mean width: 0.063
    500 slope coverage: 0.939 mean width: 0.348
    500 intercept coverage: 0.947 mean width: 1.827
    500 AUC coverage: 0.952 mean width: 0.04
    POP_AUC: 0.9373
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from ml_model_audit.bootstrap import interval_for_seed
from ml_model_audit.synth import generate_binary

x_big, p_big, y_big = generate_binary(seed=999, n_rows=1_000_000)
POP_AUC = roc_auc_score(y_big, p_big)


def coverage(n_rows, n_seeds=200):
    results = {"slope": [], "intercept": [], "AUC": []}
    for seed in range(n_seeds):
        out = interval_for_seed(seed, planted_auc=POP_AUC, n_rows=n_rows)
        for name, (lo, hi, planted) in out.items():
            results[name].append((lo <= planted <= hi, hi - lo))
    for name, rows in results.items():
        hits = np.array([r[0] for r in rows])
        widths = np.array([r[1] for r in rows])
        print(
            n_rows,
            name,
            "coverage:",
            round(hits.mean(), 3),
            "mean width:",
            round(widths.mean(), 3),
        )


coverage(200, n_seeds=1000)
coverage(500, n_seeds=1000)
print("POP_AUC:", round(POP_AUC, 4))
