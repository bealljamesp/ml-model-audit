"""Compare four linkage methods for agglomerative (hierarchical) clustering with k = 3.

Uses generate_clusters with the default seed (42) and 200 rows. Each linkage starts with
every point as its own cluster and merges the closest pair until 3 clusters remain. The
linkage defines "closest": ward minimizes the increase in within-cluster variance,
average uses mean pairwise distance, complete uses the largest pairwise distance, and
single uses the smallest, which can chain separate groups together. The script prints
each linkage's adjusted Rand index against the planted labels and its cluster sizes.

Run from the repo root:
    PYTHONPATH=src python scripts/hierarchical_fit.py

Output from the run:
    ward      ARI 0.9694  sizes [57, 69, 74]
    average   ARI 0.9856  sizes [59, 69, 72]
    complete  ARI 0.9856  sizes [59, 69, 72]
    single    ARI 0.5012  sizes [1, 57, 142]
"""

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from ml_model_audit.synth import generate_clusters

X, true_label = generate_clusters()

for linkage in ["ward", "average", "complete", "single"]:
    model = AgglomerativeClustering(n_clusters=3, linkage=linkage)
    labels = model.fit_predict(X)
    sizes = sorted(int(np.sum(labels == c)) for c in range(3))
    print(
        f"{linkage:<9} ARI {adjusted_rand_score(true_label, labels):.4f}  sizes {sizes}"
    )
