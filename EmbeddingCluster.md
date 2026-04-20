# EmbeddingCluster

Purpose-built clustering pipeline for dense embedding vectors. Combines L2 normalization, randomized PCA, spherical K-means, and evaluation into a single call.

**Import:** `from rustcluster.experimental import EmbeddingCluster`

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_clusters` | int | 50 | Number of clusters |
| `reduction_dim` | int or None | 128 | Target PCA dimensionality. None skips reduction. |
| `max_iter` | int | 100 | Maximum spherical K-means iterations |
| `tol` | float | 1e-6 | Convergence tolerance (angular shift) |
| `random_state` | int | 0 | Seed for reproducibility |
| `n_init` | int | 5 | Number of initializations (best objective wins) |
| `reduction` | str | `"pca"` | `"pca"`, `"matryoshka"`, or `"none"` |

## Methods

| Method | Description |
|--------|-------------|
| `fit(X)` | Run full pipeline. X is (n, d) float32 or float64. Returns self. |
| `refine_vmf()` | Refine with von Mises-Fisher mixture model. Requires fit() first. |

## Properties (after fit)

| Property | Type | Description |
|----------|------|-------------|
| `labels_` | int array (n,) | Hard cluster assignments |
| `cluster_centers_` | float64 array (k, d') | Unit-norm centroids in reduced space |
| `objective_` | float | Sum of cosine similarities (higher = better) |
| `n_iter_` | int | Iterations in the best run |
| `representatives_` | int array (k,) | Index of most representative point per cluster |
| `intra_similarity_` | float array (k,) | Per-cluster avg cosine similarity to centroid |
| `resultant_lengths_` | float array (k,) | Directional concentration [0, 1] |
| `reduced_data_` | float64 array or None | PCA-reduced, L2-normalized data. Returns a copy. |

## Properties (after refine_vmf)

| Property | Type | Description |
|----------|------|-------------|
| `probabilities_` | float64 array (n, k) | Soft cluster membership (rows sum to 1) |
| `concentrations_` | float64 array (k,) | Per-cluster vMF concentration kappa |
| `bic_` | float | Bayesian Information Criterion (lower = better) |

## Pipeline

1. **L2 normalize** -- project all vectors to the unit sphere
2. **Dimensionality reduction** -- PCA (faer-backed), Matryoshka truncation, or skip
3. **Spherical K-means** -- cosine-similarity-maximizing K-means on the unit hypersphere
4. **Evaluation** -- representatives, intra-similarity, resultant lengths

## Examples

```python
from rustcluster.experimental import EmbeddingCluster

# Full pipeline
model = EmbeddingCluster(n_clusters=50, reduction_dim=128)
model.fit(embeddings)

# Skip PCA (pre-reduced data)
model = EmbeddingCluster(n_clusters=50, reduction_dim=None)
model.fit(X_reduced)  # ~4s

# vMF refinement
model.refine_vmf()
print(model.probabilities_.shape)  # (n, 50)
print(model.bic_)
```

## See Also

- [Embedding Clustering Guide](Embedding-Clustering) -- full workflow
- [EmbeddingReducer](EmbeddingReducer) -- standalone reducer for fit-once-cluster-many
