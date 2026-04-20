# HDBSCAN

Hierarchical DBSCAN with stability-based cluster extraction. Automatically determines the number of clusters, handles varying-density clusters, and provides soft membership probabilities.

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `min_cluster_size` | int | 5 | Minimum cluster size |
| `min_samples` | int or None | None | Core distance parameter. None defaults to min_cluster_size. |
| `metric` | str | `"euclidean"` | `"euclidean"`, `"cosine"`, or `"manhattan"` |
| `cluster_selection_epsilon` | float | 0.0 | Merge clusters below this distance threshold |

## Methods

| Method | Description |
|--------|-------------|
| `fit(X)` | Fit HDBSCAN. X is (n, d) float32 or float64. Returns self. |

## Properties (after fit)

| Property | Type | Description |
|----------|------|-------------|
| `labels_` | int array (n,) | Cluster assignments. -1 = noise. |
| `probabilities_` | float array (n,) | Soft membership [0, 1]. Higher = more confident. |
| `cluster_persistence_` | float array (k,) | Per-cluster stability. Higher = more robust. |

## Example

```python
from rustcluster import HDBSCAN

model = HDBSCAN(min_cluster_size=50)
model.fit(X)

n_clusters = len(set(model.labels_)) - (1 if -1 in model.labels_ else 0)
n_noise = sum(model.labels_ == -1)
print(f"Clusters: {n_clusters}, Noise: {n_noise}")

# Soft membership
confident = model.probabilities_ > 0.8
print(f"High-confidence: {confident.sum()}")

# Cluster stability
for i, p in enumerate(model.cluster_persistence_):
    print(f"Cluster {i}: persistence={p:.3f}")
```

## Notes

- **Does not require specifying K.** Finds natural clusters via stability analysis.
- **KD-tree acceleration** for euclidean/manhattan when d <= 16.
- **`min_cluster_size`** is the most important parameter. Increase for fewer larger clusters.
- Unlike DBSCAN, HDBSCAN handles clusters of varying density.
