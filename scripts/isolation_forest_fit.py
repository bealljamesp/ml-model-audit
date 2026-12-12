"""Flag outliers with Isolation Forest and compare them to DBSCAN's noise points.

Uses generate_clusters with the default seed (42) and 200 rows. Isolation Forest
builds random trees that split on random features at random values; outliers are
isolated in fewer splits. contamination=0.05 sets the cutoff to flag about 5% of
points (10 of 200), matching the DBSCAN noise count from dbscan_fit.py. The script
prints how many points each method flags, how many are flagged by both, the
five most anomalous row indices (lowest score_samples) and how many of them are
flagged by DBSCAN.

Run from the repo root:
    PYTHONPATH=src python scripts/isolation_forest_fit.py

Output from the run:
    flagged by Isolation Forest: 10
    noise points from DBSCAN: 10
    flagged by both: 7
    most anomalous rows: [20, 156, 75, 64, 190]
    of the top 5, flagged by DBSCAN: 5
"""

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest

from ml_model_audit.synth import generate_clusters

X, true_label = generate_clusters()

iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
iso_pred = iso.fit_predict(X)
flagged = iso_pred == -1

db_labels = DBSCAN(eps=1.0, min_samples=5).fit_predict(X)
db_noise = db_labels == -1

print("flagged by Isolation Forest:", int(flagged.sum()))
print("noise points from DBSCAN:", int(db_noise.sum()))
print("flagged by both:", int(np.sum(flagged & db_noise)))
top5 = np.argsort(iso.score_samples(X))[:5]
print("most anomalous rows:", top5.tolist())
print("of the top 5, flagged by DBSCAN:", int(db_noise[top5].sum()))
