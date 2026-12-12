"""Run PCA on five columns: the two cluster coordinates plus three columns of small noise.

Uses generate_clusters with the default seed (42) for the x and y columns, then adds
three columns of noise with standard deviation 0.1 from a separate generator (seed 42).
The data has real structure in two directions and almost none in the other three. PCA
finds directions of greatest variance without labels. explained_variance_ratio_ shows
the share each component captures; components_ shows which original columns each
component is built from. The data is not standardized, since standardizing would give
the noise columns the same scale as the signal.

Run from the repo root:
    PYTHONPATH=src python scripts/pca_fit.py

Output from the run:
    explained variance ratio: [0.648, 0.3502, 0.0007, 0.0006, 0.0005]
    component 1 loadings: [0.641, 0.768, -0.0, 0.002, -0.0]
    component 2 loadings: [0.768, -0.641, -0.001, 0.006, -0.0]

"""

import numpy as np
from sklearn.decomposition import PCA

from ml_model_audit.synth import generate_clusters

X2, true_label = generate_clusters()
rng = np.random.default_rng(42)
noise = rng.normal(0.0, 0.1, size=(X2.shape[0], 3))
X = np.hstack([X2, noise])

pca = PCA(n_components=5)
pca.fit(X)

print("explained variance ratio:", np.round(pca.explained_variance_ratio_, 4).tolist())
print("component 1 loadings:", np.round(pca.components_[0], 3).tolist())
print("component 2 loadings:", np.round(pca.components_[1], 3).tolist())
