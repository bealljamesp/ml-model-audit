"""
Complete-case regression bias under three missing-data mechanisms (MCAR, MAR, MNAR), across 1,000 seeds.

Each seed generates 200 rows with generate_correlated (rho 0.9, planted slopes 2.0 on x1 and 1.0 on x2). 30% of y is set to missing under each mechanism. Two complete-case models are fit on the observed rows: x1 only, and x1 with x2. Bias is the mean slope minus the planted 2.0.

Run: PYTHONPATH=src python scripts/missing_data.py

Output:
    mcar x1 only bias: 0.9 x1 + x2 bias: 0.001
    mar x1 only bias: 0.755 x1 + x2 bias: -0.0
    mnar x1 only bias: 0.575 x1 + x2 bias: -0.197
"""

import numpy as np

from ml_model_audit.missing import complete_case_slopes


def bias_table(mechanism, n_seeds=1000):
    one, two = [], []
    for seed in range(n_seeds):
        a, b = complete_case_slopes(seed, mechanism)
        one.append(a)
        two.append(b)
    one, two = np.array(one), np.array(two)
    print(
        mechanism,
        "x1 only bias:",
        round(one.mean() - 2.0, 3),
        "x1 + x2 bias:",
        round(two.mean() - 2.0, 3),
    )


for m in ["mcar", "mar", "mnar"]:
    bias_table(m)
