"""
Fit DBSCAN to one synthetic cluster dataset and compare it to the planted clusters.

Uses generate_clusters with the default seed (42) and 200 rows: three planted groups.
DBSCAN gets no k. It uses eps=1.0, the search radius around each point, and
min_samples=5, the number of neighbors a point needs within that radius to be a core
point. Points not reachable from any core point get label -1 (noise). The script
prints the number of clusters found, the number of noise points, the adjusted
Rand index on the points DBSCAN did not mark as noise, the sizes of the clusters found,
and the distances of the noise points to the nearest planted center.

Run from the repo root:
    PYTHONPATH=src python scripts/dbscan_fit.py

Output from the run:
    clusters found: 3
    noise points: 10
    adjusted Rand index (non-noise): 1.0
    cluster sizes: {0: 55, 1: 68, 2: 67}
    noise point [7.   7.91] distance to nearest planted center 3.53
    noise point [7.52 6.88] distance to nearest planted center 3.14
    noise point [7.91 3.83] distance to nearest planted center 3.13
    noise point [1.47 3.43] distance to nearest planted center 2.96
    noise point [6.62 2.94] distance to nearest planted center 2.62
    noise point [3.42 6.48] distance to nearest planted center 2.16
    noise point [-2.31  0.05] distance to nearest planted center 2.31
    noise point [-1.48 -2.33] distance to nearest planted center 2.76
    noise point [1.95 2.08] distance to nearest planted center 2.85
    noise point [0.01 8.6 ] distance to nearest planted center 2.6
"""

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score

from ml_model_audit.synth import PLANTED_CENTERS, generate_clusters

X, true_label = generate_clusters()

db = DBSCAN(eps=1.0, min_samples=5)
labels = db.fit_predict(X)

clusters = set(labels) - {-1}
keep = labels != -1

print("clusters found:", len(clusters))
print("noise points:", int(np.sum(~keep)))
print(
    "adjusted Rand index (non-noise):",
    round(adjusted_rand_score(true_label[keep], labels[keep]), 4),
)

print("cluster sizes:", {int(c): int(np.sum(labels == c)) for c in sorted(clusters)})

planted = np.asarray(PLANTED_CENTERS)
for pt in X[~keep]:
    dist = np.linalg.norm(planted - pt, axis=1)
    print(
        "noise point",
        np.round(pt, 2),
        "distance to nearest planted center",
        round(dist.min(), 2),
    )
