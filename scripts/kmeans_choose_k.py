"""Compare k-means solutions for k = 2 to 6 using inertia and silhouette score.

Uses generate_clusters with the default seed (42) and 200 rows. The data has three
planted groups, so a good choice of k should be 3. Inertia is the total squared
distance from each point to its center. It always falls as k grows, so look for an
elbow. The silhouette score averages how well each point fits its own cluster compared
with the nearest other cluster, from -1 to 1. Higher is better, and it can fall as k
grows, so it can select a k without an elbow.

Run from the repo root:
    PYTHONPATH=src python scripts/kmeans_choose_k.py

Output from the run:
    k 2  inertia 1382.7  silhouette 0.5455
    k 3  inertia 390.6  silhouette 0.6787
    k 4  inertia 322.3  silhouette 0.5625
    k 5  inertia 278.1  silhouette 0.4666
    k 6  inertia 240.6  silhouette 0.4683

"""

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from ml_model_audit.synth import generate_clusters

X, true_label = generate_clusters()

for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X)
    sil = silhouette_score(X, km.labels_)
    print(f"k {k}  inertia {km.inertia_:.1f}  silhouette {sil:.4f}")
