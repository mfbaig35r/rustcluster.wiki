# Distance Metrics

rustcluster supports three distance metrics across all algorithms.

## Metrics

### Euclidean (L2)

Default metric. Measures straight-line distance. KD-tree accelerated for d <= 16. Hamerly optimization available for KMeans.

Aliases: `"euclidean"`, `"l2"`

### Cosine

Measures angular similarity: `distance = 1 - cos(a, b)`. Best for normalized embeddings and text vectors. No KD-tree or Hamerly -- uses brute force.

Alias: `"cosine"`

### Manhattan (L1)

Sum of absolute differences. More robust to outliers than euclidean. KD-tree accelerated for d <= 16.

Aliases: `"manhattan"`, `"cityblock"`, `"l1"`

## Algorithm Support

| Algorithm | Euclidean | Cosine | Manhattan |
|-----------|-----------|--------|-----------|
| KMeans | Yes (Hamerly) | Yes (Lloyd) | Yes (Lloyd) |
| MiniBatchKMeans | Yes | Yes | Yes |
| DBSCAN | Yes (KD-tree d<=16) | Yes (brute) | Yes (KD-tree d<=16) |
| HDBSCAN | Yes (KD-tree d<=16) | Yes (brute) | Yes (KD-tree d<=16) |
| Agglomerative | Yes (all linkages) | Yes (not ward) | Yes (not ward) |
| EmbeddingCluster | N/A (uses cosine internally) | | |

## Usage

```python
from rustcluster import KMeans, DBSCAN

KMeans(n_clusters=5, metric="cosine").fit(X)
DBSCAN(eps=0.3, metric="manhattan").fit(X)
```

## Notes

- **Ward linkage** requires euclidean -- use `"average"` or `"complete"` with cosine/manhattan.
- **KD-tree** activates automatically for euclidean/manhattan when d <= 16.
- For **embedding data**, use `metric="cosine"` or use [EmbeddingCluster](EmbeddingCluster) which handles cosine geometry internally.
