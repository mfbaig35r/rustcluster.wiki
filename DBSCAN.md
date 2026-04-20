# DBSCAN

Density-Based Spatial Clustering of Applications with Noise. Finds clusters of arbitrary shape and identifies outliers as noise (label -1). Does not require specifying the number of clusters.

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `eps` | float | 0.5 | Maximum distance between neighbors |
| `min_samples` | int | 5 | Minimum points to form a dense region |
| `metric` | str | `"euclidean"` | `"euclidean"`, `"cosine"`, or `"manhattan"` |

## Methods

| Method | Description |
|--------|-------------|
| `fit(X)` | Fit DBSCAN. X is (n, d) float32 or float64. Returns self. |

## Properties (after fit)

| Property | Type | Description |
|----------|------|-------------|
| `labels_` | int array (n,) | Cluster assignments. -1 = noise. |
| `core_sample_indices_` | int array | Indices of core points |

## Example

```python
from rustcluster import DBSCAN

model = DBSCAN(eps=0.5, min_samples=5)
model.fit(X)

n_clusters = len(set(model.labels_)) - (1 if -1 in model.labels_ else 0)
n_noise = sum(model.labels_ == -1)
print(f"Clusters: {n_clusters}, Noise: {n_noise}")
```

## Notes

- **KD-tree acceleration** is used for euclidean and manhattan metrics when d <= 16, reducing neighbor queries from O(n^2) to O(n log n). This provides 10-200x speedup.
- **Cosine distance** uses brute-force neighbor search (no KD-tree).
- The `eps` parameter is critical -- too small produces all noise, too large merges everything.
- Unlike K-Means, DBSCAN handles non-convex clusters and doesn't require specifying K.
