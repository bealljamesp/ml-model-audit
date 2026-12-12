"""

Plot dendrograms for four linkage methods on the synthetic cluster data.

Uses generate_clusters with the default seed (42) and 200 rows. Each panel is the tree
of merges for one linkage: the x-axis lists the points (labels hidden), and the y-axis
is the distance at which two clusters merged. A cut across a long vertical gap gives
the natural number of clusters. The ward panel has a large gap: the groups finish their
internal merges around height 1.0 to 1.34, so single linkage separates the groups less cleanly.
The script saves scripts/hierarchical_dendrograms.png and opens a window. It prints nothing.

Run from the repo root:
    PYTHONPATH=src python scripts/hierarchical_dendrogram.py

Saved output:
    scripts/hierarchical_dendrograms.png

"""

import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

from ml_model_audit.synth import generate_clusters

X, true_label = generate_clusters()

methods = ["ward", "average", "complete", "single"]
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

for ax, method in zip(axes.ravel(), methods):
    Z = linkage(X, method=method)
    dendrogram(Z, ax=ax, no_labels=True)
    ax.set_title(method)
    ax.set_ylabel("merge distance")

fig.tight_layout()
fig.savefig("scripts/hierarchical_dendrograms.png", dpi=120)
plt.show()
