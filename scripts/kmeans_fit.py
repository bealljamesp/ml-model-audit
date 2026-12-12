"""Fit k-means to one synthetic cluster dataset and compare it to the planted clusters.

Uses generate_clusters with the default seed (42) and 200 rows: three groups around
the planted centers in PLANTED_CENTERS. k-means gets no labels, only the coordinates,
with k = 3 and 10 random starts (n_init), keeping the best run. random_state fixes
the starts. The adjusted Rand index compares the groupings and ignores label numbers:
1 is a perfect match, and near 0 is chance. Each fitted center is matched to its
nearest planted center.

Run from the repo root:
    PYTHONPATH=src python scripts/kmeans_fit.py

Output from the run:
    adjusted Rand index: 1.0
    fitted center [-0.08  6.04] nearest planted [0.0, 6.0] distance 0.085
    fitted center [ 0.01 -0.18] nearest planted [0.0, 0.0] distance 0.185
    fitted center [5.12 5.08] nearest planted [5.0, 5.0] distance 0.148
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from ml_model_audit.synth import PLANTED_CENTERS, generate_clusters

X, true_label = generate_clusters()

km = KMeans(n_clusters=3, n_init=10, random_state=42)
km.fit(X)

print("adjusted Rand index:", round(adjusted_rand_score(true_label, km.labels_), 4))

planted = np.asarray(PLANTED_CENTERS)
for c in km.cluster_centers_:
    dist = np.linalg.norm(planted - c, axis=1)
    print(
        "fitted center",
        np.round(c, 2),
        "nearest planted",
        planted[dist.argmin()].tolist(),
        "distance",
        round(dist.min(), 3),
    )
