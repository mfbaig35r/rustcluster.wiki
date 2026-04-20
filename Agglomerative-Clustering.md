# Agglomerative Clustering

Bottom-up hierarchical clustering. Starts with each point as its own cluster and merges the closest pair at each step until n_clusters remain.

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_clusters` | int | 2 | Number of clusters |
| `linkage` | str | `"ward"` | `"ward"`, `"complete"`, `"average"`, or `"single"` |
| `metric` | str | `"euclidean"` | Distance metric. Ward linkage requires euclidean. |

## Methods

| Method | Description |
|--------|-------------|
| `fit(X)` | Fit clustering. X is (n, d) float32 or float64. Returns self. |

## Properties (after fit)

| Property | Type | Description |
|----------|------|-------------|
| `labels_` | int array (n,) | Cluster assignments |
| `children_` | int array (n-1, 2) | Merge history |
| `distances_` | float array (n-1,) | Distance at each merge step |

## Linkage Methods

| Linkage | Description | When to Use |
|---------|-------------|-------------|
| `"ward"` | Minimizes within-cluster variance | Default. Equal-sized clusters. Requires euclidean. |
| `"complete"` | Maximum distance between members | Compact clusters. Sensitive to outliers. |
| `"average"` | Mean distance between all pairs | Balance between ward and single. |
| `"single"` | Minimum distance between members | Chain-like clusters. Sensitive to noise. |

## Example

```python
from rustcluster import AgglomerativeClustering

model = AgglomerativeClustering(n_clusters=5, linkage="ward")
model.fit(X)

# Cosine distance (use average or complete, not ward)
model = AgglomerativeClustering(
    n_clusters=10, linkage="average", metric="cosine"
)
model.fit(embeddings)
```

## Notes

- **Ward linkage** requires euclidean distance.
- **Memory**: O(n^2) for the distance matrix. Not recommended for n > 50,000.
- **`children_`** provides the full merge dendrogram.
