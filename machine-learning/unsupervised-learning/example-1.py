"""Unsupervised Learning Example 1: K-Means Clustering.

Groups unlabeled data points into clusters using K-Means, prints the learned
cluster centers and cluster sizes, and reports the silhouette score.
"""

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
import numpy as np


def main() -> None:
    # Generate synthetic unlabeled data with 3 natural groups
    X, _ = make_blobs(
        n_samples=300,
        centers=3,
        cluster_std=0.60,
        random_state=42,
    )

    print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")

    # Fit K-Means clustering (no target labels used)
    n_clusters = 3
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = model.fit_predict(X)

    # Summarize results
    score = silhouette_score(X, labels)
    unique_labels, counts = np.unique(labels, return_counts=True)

    print(f"\nNumber of clusters: {n_clusters}")
    print(f"Silhouette Score: {score:.3f}\n")
    print("Cluster sizes:")
    for label, count in zip(unique_labels, counts):
        print(f"  Cluster {label}: {count} points")

    print("\nCluster centers:")
    for idx, center in enumerate(model.cluster_centers_):
        print(f"  Cluster {idx}: ({center[0]:.2f}, {center[1]:.2f})")

    # Assign a new unlabeled point to the nearest cluster
    sample = [[0.0, 2.0]]
    predicted_cluster = model.predict(sample)[0]
    print(f"\nSample {sample[0]} -> Assigned cluster: {predicted_cluster}")


if __name__ == "__main__":
    main()
